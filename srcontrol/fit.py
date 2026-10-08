"""PySR runner: one PySRRegressor per equation, all fits in one Python process.

    .venv/bin/python -m srcontrol.fit --config runs/g4/configs/<name>.json \\
        --sample runs/g4/data/<sample> [--random-state <int>] \\
        [--equations <model_id>[:<variable>] ...] [--out <run dir under runs/>]

For each selected equation of the 10 stratum A models:
- X: every dynamic species of the model (data/models.json dynamic_species order), all replicates
  and times of the sample pooled, shape (R*M, S); y: that species' dXdt, shape (R*M,)
  The deposited right-hand side is never read.
- Inside PySR the inputs are named x0..x{S-1}; the mapping x_i -> species name is stored with each
  equation, so species names such as C, Q, S, E, I, N never meet PySR or sympy reserved names.
- The regressor is built from the config's pysr_params alone, plus output_directory=<run>/pysr and
  run_id=<model_id>__<variable>. --random-state replaces the config's
  random_state.

Before the first equation, a warm-up fit (niterations=1, same config, 200 rows of synthetic
Uniform(0.5, 1.5) inputs with y = x0*x1, numpy seed 0, not a model of this project) pays the Julia
compile cost, so every equation gets the same search budget. Julia compile time is recorded as
import time plus warm-up wall time.

PYTHON_JULIACALL_THREADS is set before pysr is imported, unless already set, to the first available
of: len(os.sched_getaffinity(0)) (the CPUs this process may run on; not available on macOS),
os.cpu_count(). The value and its source are stored in
run_meta.json (threads).

Output (<run dir>):
  hof/<model_id>__<variable>.json   hall of fame (complexity, loss, score, equation) and the
                                    variable-name mapping
  pysr/<model_id>__<variable>/      PySR's own hall_of_fame.csv and checkpoint
  run_meta.json                     config and hash, random_state, sample seed and path, versions,
                                    per-equation wall time, Julia compile time, manifest_hash

This module imports pysr and must never import roadrunner (JIT conflict); samples are read from
.npz files written by srcontrol.synth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.recovery import MODELS_PATH, REPO_ROOT, _manifest_hash

RUNS_DIR = REPO_ROOT / "runs"
WARMUP_ROWS = 200


def stratum_a_models() -> list[dict]:
    models = json.loads(MODELS_PATH.read_text())["models"]
    return [m for m in models if m["stratum"] == "A"]


def config_hash(config: dict) -> str:
    """sha256 of the config as canonical JSON (sorted keys, no whitespace)."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _under_runs(path: Path) -> Path:
    path = path.resolve()
    runs = RUNS_DIR.resolve()
    if runs not in path.parents:
        raise SystemExit(f"output must be under {runs}; got {path}")
    return path


def _num(value) -> float | str:
    value = float(value)
    return value if math.isfinite(value) else str(value)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    return obj


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(obj), indent=2) + "\n")
    tmp.replace(path)


def thread_count() -> tuple[int, str]:
    """(threads, source): the process CPU affinity where the platform provides it, else
    os.cpu_count()."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)), "os.sched_getaffinity(0)"
    return int(os.cpu_count() or 1), "os.cpu_count()"


def select_equations(models: list[dict], tokens: Sequence[str] | None) -> list[tuple[dict, str]]:
    """(model, variable) pairs in data/models.json order, restricted to tokens if given."""
    pairs = [(m, eq["variable"]) for m in models for eq in m["equations"]]
    if not tokens:
        return pairs
    wanted = set()
    known_models = {m["model_id"] for m in models}
    known_pairs = {(m["model_id"], v) for m, v in pairs}
    for token in tokens:
        mid, _, var = token.partition(":")
        if mid not in known_models:
            raise SystemExit(f"unknown model_id in --equations: {token}")
        if var:
            if (mid, var) not in known_pairs:
                raise SystemExit(f"unknown equation in --equations: {token}")
            wanted.add((mid, var))
        else:
            wanted.update(p for p in known_pairs if p[0] == mid)
    return [(m, v) for m, v in pairs if (m["model_id"], v) in wanted]


def load_equation_data(sample: Path, model: dict, variable: str):
    data = np.load(sample / f"{model['model_id']}.npz")
    species = [str(s) for s in data["species"]]
    if species != list(model["dynamic_species"]):
        raise SystemExit(f"{model['model_id']}: sample species {species} differ from "
                         f"dynamic_species {model['dynamic_species']}")
    X_all, dXdt = np.asarray(data["X"], dtype=float), np.asarray(data["dXdt"], dtype=float)
    R, M, S = X_all.shape
    j = species.index(variable)
    X = X_all.reshape(R * M, S)
    y = dXdt[..., j].reshape(R * M)
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise RuntimeError(f"{model['model_id']}:{variable}: non-finite values in sample")
    return species, X, y, (R, M, S)


def hall_of_fame(model, csv_dir: Path) -> list[dict]:
    """Rows of PySR's hall_of_fame.csv (.bak first, as PySR reads it), losses parsed with float()
    from the CSV text; PySR's score column from model.equations_ alongside."""
    path = csv_dir / "hall_of_fame.csv.bak"
    if not path.exists():
        path = csv_dir / "hall_of_fame.csv"
    with path.open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    eqs = model.equations_
    if len(csv_rows) != len(eqs):
        raise RuntimeError(f"{path}: {len(csv_rows)} rows, equations_ has {len(eqs)}")
    from pysr.utils import _preprocess_julia_floats  # the conversion PySR applies on reading

    rows = []
    for (idx, row), raw in zip(eqs.iterrows(), csv_rows):
        equation = _preprocess_julia_floats(raw["Equation"])
        reference = row["equation"]
        if isinstance(reference, str):
            same_equation = equation == reference
        else:
            # pandas infers a numeric Equation column when every row of the front is a bare
            # constant, so equations_ holds a float where the CSV text holds its decimal form;
            # compare the two as numbers rather than as text.
            same_equation = float(equation) == float(reference)
        if int(raw["Complexity"]) != int(row["complexity"]) or not same_equation:
            raise RuntimeError(f"{path}: row {idx} differs from equations_")
        rows.append({
            "index": int(idx),
            "complexity": int(raw["Complexity"]),
            "loss": _num(float(_preprocess_julia_floats(raw["Loss"]))),
            "pysr_score": _num(row["score"]) if "score" in eqs.columns else None,
            "equation": equation,
        })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.fit", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="config JSON (runs/g4/configs/<name>.json)")
    parser.add_argument("--sample", required=True, help="sample directory written by srcontrol.synth")
    parser.add_argument("--random-state", type=int, help="PySR random_state (default: config's)")
    parser.add_argument("--equations", nargs="*", help="subset: <model_id> or <model_id>:<variable>")
    parser.add_argument("--out", help="run directory under runs/ (default "
                                      "<config output_root>/<config>-rs<random_state>-<sample>)")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    params = dict(config["pysr_params"])
    random_state = args.random_state if args.random_state is not None else params.get("random_state")
    if random_state is None:
        parser.error("no random_state in config and none given")
    params["random_state"] = int(random_state)
    random_state_source = "--random-state" if args.random_state is not None else "config"

    sample = Path(args.sample)
    sample_meta = json.loads((sample / "meta.json").read_text())
    name = f"{config['name']}-rs{random_state}-{sample.resolve().name}"
    out = _under_runs(Path(args.out) if args.out else REPO_ROOT / config["output_root"] / name)
    if (out / "run_meta.json").exists():
        raise SystemExit(f"{out}/run_meta.json exists; choose another --out")
    (out / "hof").mkdir(parents=True, exist_ok=True)
    (out / "pysr").mkdir(parents=True, exist_ok=True)

    manifest_hash = _manifest_hash()
    print(f"manifest_hash {manifest_hash}", flush=True)
    if sample_meta.get("manifest_hash") != manifest_hash:
        raise SystemExit(f"sample manifest_hash {sample_meta.get('manifest_hash')} differs from "
                         f"data/ {manifest_hash}")
    pairs = select_equations(stratum_a_models(), args.equations)

    threads_env_preset = "PYTHON_JULIACALL_THREADS" in os.environ
    if threads_env_preset:
        threads_source = "PYTHON_JULIACALL_THREADS preset in environment"
    else:
        n_threads, threads_source = thread_count()
        os.environ["PYTHON_JULIACALL_THREADS"] = str(n_threads)
    threads_env = os.environ["PYTHON_JULIACALL_THREADS"]

    meta = {
        "command": " ".join([".venv/bin/python -m srcontrol.fit"]
                            + list(sys.argv[1:] if argv is None else argv)),
        "status": "starting",
        "manifest_hash": manifest_hash,
        "config": {"path": rel(config_path), "sha256_canonical_json": config_hash(config),
                   "sha256_file": hashlib.sha256(config_bytes).hexdigest(), "content": config},
        "random_state": int(random_state),
        "random_state_source": random_state_source,
        "pysr_params_used": params,
        "sample": {
            "path": rel(sample), "seed": sample_meta["seed"], "P": sample_meta["P"],
            "N": sample_meta["N"], "M": sample_meta["M"],
            "manifest_hash": sample_meta["manifest_hash"],
            "per_model": {mid: {k: rec[k] for k in ("draws", "failures", "replicates")}
                          for mid, rec in sample_meta["models"].items()},
        },
        "equations_requested": [f"{m['model_id']}:{v}" for m, v in pairs],
        "threads": {"PYTHON_JULIACALL_THREADS": threads_env, "source": threads_source,
                    "preset_in_environment": threads_env_preset,
                    "sched_getaffinity": (len(os.sched_getaffinity(0))
                                          if hasattr(os, "sched_getaffinity") else None),
                    "os_cpu_count": os.cpu_count()},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pysr": metadata.version("pysr")},
        "timing": {},
        "equations": [],
        "errors": [],
    }
    meta_path = out / "run_meta.json"
    write_json(meta_path, meta)

    t0 = time.perf_counter()
    import pysr  # noqa: E402  (after PYTHON_JULIACALL_THREADS is set)
    from pysr import PySRRegressor, jl
    import_s = time.perf_counter() - t0
    meta["versions"].update({
        "pysr_module": pysr.__version__,
        "julia": str(jl.seval("string(VERSION)")),
        "SymbolicRegression_jl": str(jl.seval("string(pkgversion(SymbolicRegression))")),
    })
    meta["threads"]["julia_nthreads"] = int(jl.seval("Threads.nthreads()"))
    print(f"pysr {meta['versions']['pysr_module']} julia {meta['versions']['julia']} "
          f"SymbolicRegression {meta['versions']['SymbolicRegression_jl']} "
          f"threads {meta['threads']['julia_nthreads']} import {import_s:.1f} s", flush=True)

    # Warm-up: pays JIT compilation before the timed equations.
    rng = np.random.default_rng(0)
    Xw = rng.uniform(0.5, 1.5, size=(WARMUP_ROWS, 2))
    yw = Xw[:, 0] * Xw[:, 1]
    warm_params = {**params, "niterations": 1}
    t1 = time.perf_counter()
    PySRRegressor(**warm_params, output_directory=str(out / "pysr"), run_id="warmup").fit(Xw, yw)
    warmup_s = time.perf_counter() - t1
    meta["timing"] = {
        "import_pysr_s": import_s,
        "warmup_fit_s": warmup_s,
        "julia_compile_s": import_s + warmup_s,
        "julia_compile_definition": ("import pysr (juliacall start, using SymbolicRegression) plus "
                                     "the warm-up fit (niterations=1, same config); an upper "
                                     "bound, as it includes one search iteration"),
        "warmup_data": f"{WARMUP_ROWS} rows, x0, x1 ~ Uniform(0.5, 1.5) from "
                       "numpy.random.default_rng(0), y = x0*x1",
    }
    meta["status"] = "running"
    write_json(meta_path, meta)
    print(f"warm-up {warmup_s:.1f} s; julia compile {import_s + warmup_s:.1f} s", flush=True)

    for k, (model, variable) in enumerate(pairs, 1):
        mid = model["model_id"]
        key = f"{mid}__{variable}"
        entry = {"model_id": mid, "variable": variable, "hof": f"hof/{key}.json"}
        try:
            species, X, y, shape = load_equation_data(sample, model, variable)
            names = [f"x{i}" for i in range(len(species))]
            reg = PySRRegressor(**params, output_directory=str(out / "pysr"), run_id=key)
            t2 = time.perf_counter()
            reg.fit(X, y)
            wall = time.perf_counter() - t2
            hof = hall_of_fame(reg, out / "pysr" / key)
            best_idx = int(reg.get_best().name) if len(reg.equations_) else None
            record = {
                "model_id": mid, "variable": variable, "target_column": species.index(variable),
                "variable_names": dict(zip(names, species)),
                "inputs": species, "rows": int(X.shape[0]),
                "sample_shape_RMS": list(shape),
                "random_state": int(random_state), "sample_seed": sample_meta["seed"],
                "wall_time_s": wall,
                "pysr_model_selection": reg.model_selection,
                "pysr_selected_index": best_idx,
                "hall_of_fame": hof,
                "pysr_csv": rel(out / "pysr" / key / "hall_of_fame.csv"),
            }
            write_json(out / "hof" / f"{key}.json", record)
            entry.update({"wall_time_s": wall, "n_front": len(hof), "error": None})
            print(f"[{k}/{len(pairs)}] {mid} {variable}: {wall:.1f} s, front {len(hof)}, "
                  f"min loss {min((float(r['loss']) for r in hof), default=float('nan')):.3g}",
                  flush=True)
        except Exception as exc:  # recorded; the run continues with the next equation
            entry.update({"wall_time_s": None, "n_front": 0, "error": repr(exc),
                          "traceback": traceback.format_exc()})
            meta["errors"].append(f"{mid}:{variable}: {exc!r}")
            print(f"[{k}/{len(pairs)}] {mid} {variable}: ERROR {exc!r}", flush=True)
        meta["equations"].append(entry)
        write_json(meta_path, meta)

    walls = [e["wall_time_s"] for e in meta["equations"] if e["wall_time_s"] is not None]
    meta["timing"].update({
        "equations_fitted": len(walls),
        "wall_time_s_min": min(walls, default=None),
        "wall_time_s_median": float(np.median(walls)) if walls else None,
        "wall_time_s_max": max(walls, default=None),
        "wall_time_s_total_equations": float(sum(walls)),
        "wall_time_s_process": time.perf_counter() - t0,
    })
    meta["status"] = "complete"
    write_json(meta_path, meta)
    print(f"fitted {len(walls)}/{len(pairs)}; errors {len(meta['errors'])}; wrote {rel(out)}",
          flush=True)
    return 0 if not meta["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
