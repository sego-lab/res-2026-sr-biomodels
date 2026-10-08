"""perturb-d weak-form fits: c13 PySR fits with the weak-form full objective.

    .venv/bin/python -m srcontrol.perturb_d_weak_fit fit --config runs/g4/configs/c13.json \\
        --m <M> --n <N> --h <H> --seed <8000j> --group data|data-bm --random-state <j> \\
        --out <run dir under runs/> [--equations <model_id>[:<variable>] ...]
    .venv/bin/python -m srcontrol.perturb_d_weak_fit check-loss --out <json under runs/>

fit: one run (one sample, one random_state) of the c13 search with its objective replaced by the
weak-form full objective. The regressor is
PySRRegressor(**c13 pysr_params, loss_function=<objective>, output_directory=<run>/pysr,
run_id=<model_id>__<variable>) with random_state replaced by --random-state, exactly as
srcontrol.fit builds it plus loss_function; no other PySR parameter is set. Per equation the data
are srcontrol.perturb_d_weak.pysr_inputs(M, N, seed, model_id, variable, H, norm="revised"),
imported unchanged: X (N (M - 1), S) replicate-major over every dynamic species of the model
in data/models.json (data) or candidates_gate.json record (data-bm) dynamic_species order, the
inputs named x0..x{S-1} by PySR's default naming (as srcontrol.fit); y the revised weak target at
center rows and 0.0 elsewhere; weights 1.0 at center rows and 0.0 elsewhere, passed to
PySRRegressor.fit(X, y, weights=weights). The objective reads K, H and the kernel a as literals
and ignores the weights (they enter only PySR's weighted avg_y baseline); it evaluates the full
dataset on every call (4-argument form; SymbolicRegression.jl batching, which c13 leaves at
'auto', passes the full dataset and a batch index that the objective ignores).

Model lists and equation order are those of srcontrol.perturb_c_fit.models_in_sample (data) and
srcontrol.perturb_c_bm_fit.candidate_models_in_sample (data-bm) on the screen source directory
runs/perturb-d/screen/m<M>-n100-d1/<group>/s<seed> (the weak-form sample is the first N replicates of
that directory's npz, srcontrol.perturb_d_weak.load_weak), then srcontrol.fit.select_equations. The
runs/perturb-c/models/ manifest is verified before every run (both groups); the data/ manifest
hash is srcontrol.recovery._manifest_hash (as srcontrol.fit).

Reused from srcontrol.fit unchanged: config_hash, rel, _under_runs, write_json, thread_count,
select_equations, hall_of_fame, WARMUP_ROWS (the warm-up fit). A second warm-up fit
(niterations=1, same params, the objective of this run's (M, H)) on 4 replicates x (M - 1) rows of
synthetic Uniform(0.5, 1.5) inputs (numpy seed 0, y = 0.0, weights at the centers) compiles the
objective before the timed equations, so every equation gets the same search budget.

Output layout (as srcontrol.fit, so srcontrol.pool / the pooling code read it unchanged):
  hof/<model_id>__<variable>.json   hall of fame (complexity, loss, score, equation), variable
                                    mapping, rows (N (M - 1), the PySR dataset), weak_rows
                                    (N (M - 2H)), random_state, sample_seed, wall_time_s
  pysr/<model_id>__<variable>/      PySR's own hall_of_fame.csv and checkpoint
  run_meta.json                     config (path, sha256), random_state, sample (the screen source
                                    directory path, seed, manifest_hash; M, N, H), objective
                                    (name, sha256 of the objective string per (M, H), norm),
                                    threads, versions, manifest hashes (data/ and
                                    runs/perturb-c/models/), random seeds (root seed, draw-stream child per
                                    model, scale, P, random_state), per-equation wall time

check-loss: a short check run before the full set. For (M, H) of each carried
configuration it runs one fit of one saturating equation on s80007 (c13 params with
timeout_in_seconds replaced by 20 s; a check, not a stored fit) and compares, for every
hall-of-fame row, the loss PySR reports (hall_of_fame.csv, float64) with the numpy objective
mean((F(f) - y)^2) over the centers (srcontrol.perturb_d_weak.numpy_objective, f evaluated on the
stored states by srcontrol.gap_report.tree_eval). Writes the JSON named by --out.

This module imports pysr (inside main) and never imports roadrunner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.fit as fit
import srcontrol.perturb_d_weak as weak
from srcontrol.perturb_c_bm_fit import candidate_models_in_sample, candidates_gate_sha256
from srcontrol.perturb_c_fit import models_in_sample
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.recovery import REPO_ROOT, _manifest_hash

assert "roadrunner" not in sys.modules

NORM = weak.NORM_REVISED
GROUPS = ("data", "data-bm")
CHECK_TIMEOUT_S = 20
CHECK_CASES = ((51, 80, 8, "data", "BIOMD0000000891", "w"),
               (101, 40, 8, "data-bm", "BIOMD0000001047", "delta1"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_dir(m: int, group: str, seed: int) -> Path:
    return weak.screen_dir(m) / group / f"s{seed}"


def models_for(group: str, sample: Path) -> list[dict]:
    if group == "data":
        return models_in_sample(sample)
    if group == "data-bm":
        return candidate_models_in_sample(sample)
    raise SystemExit(f"--group must be one of {GROUPS}")


def objective_record(m: int, h: int, dt: float) -> dict:
    text = weak.build_objective(m, h, dt, name=weak.objective_name(m, h))
    return {"name": weak.objective_name(m, h), "sha256": sha256_text(text), "norm": NORM,
            "source": "srcontrol.perturb_d_weak.build_objective (via pysr_inputs)",
            "text": text}


def random_seeds_block(m: int, n: int, h: int, seed: int, random_state: int,
                       model_ids: list[str]) -> dict:
    """Random-seed fields from the sample.json of the configuration (root seed, draw-stream child per
    model, scale, P) plus the PySR random_state."""
    sj = json.loads((weak.WEAK_ROOT / weak.config_name(m, n, h) / "sample.json").read_text())
    per_model = {}
    for mid in model_ids:
        rec = sj["samples"][f"s{seed}/{mid}"]
        per_model[mid] = {"draw_stream": rec["draw_stream"], "seed": rec["seed"],
                          "source_npz": rec["source_npz"],
                          "source_npz_sha256": rec["source_npz_sha256"],
                          "replicates": rec["replicates"]}
    return {"root_seed": seed, "P": sj["P"], "scale": sj["scale"], "d": sj["d"],
            "pysr_random_state": random_state, "per_model": per_model,
            "sample_json": fit.rel(weak.WEAK_ROOT / weak.config_name(m, n, h) / "sample.json")}


def warmup_weak(PySRRegressor, params: dict, m: int, h: int, dt: float, out: Path) -> float:
    """niterations=1 fit with the (M, H) objective on synthetic data (4 replicates x (M - 1))."""
    k = m - 1
    rng = np.random.default_rng(0)
    Xw = rng.uniform(0.5, 1.5, size=(4 * k, 2))
    yw = np.zeros(4 * k)
    ww = np.zeros((4, k))
    ww[:, weak.center_stored_indices(m, h)] = 1.0
    text = weak.build_objective(m, h, dt, name=weak.objective_name(m, h))
    t = time.perf_counter()
    PySRRegressor(**{**params, "niterations": 1}, loss_function=text,
                  output_directory=str(out / "pysr"), run_id="warmup_weak").fit(
        Xw, yw, weights=ww.reshape(-1))
    return time.perf_counter() - t


def run_fit(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_weak_fit fit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--random-state", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--equations", nargs="*")
    args = parser.parse_args(argv)
    if (args.m, args.n) not in weak.CONFIGS or args.h not in weak.H_VALUES:
        parser.error(f"(M, N, H) = ({args.m}, {args.n}, {args.h}) is not a weak-form configuration")

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    params = dict(config["pysr_params"])
    params["random_state"] = int(args.random_state)

    sample = source_dir(args.m, args.group, args.seed)
    sample_meta = json.loads((sample / "meta.json").read_text())
    if sample_meta.get("seed") != args.seed:
        raise SystemExit(f"{sample}/meta.json seed {sample_meta.get('seed')} != {args.seed}")
    out = fit._under_runs(Path(args.out))
    if (out / "run_meta.json").exists():
        raise SystemExit(f"{out}/run_meta.json exists; choose another --out")
    (out / "hof").mkdir(parents=True, exist_ok=True)
    (out / "pysr").mkdir(parents=True, exist_ok=True)

    check = verify_models_manifest()
    if check["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models/ manifest check failed: {check['problems']}")
    manifest_hash = _manifest_hash()
    if sample_meta.get("manifest_hash") != manifest_hash:
        raise SystemExit(f"sample manifest_hash {sample_meta.get('manifest_hash')} differs from "
                         f"data/ {manifest_hash}")
    print(f"manifest_hash {manifest_hash}; models_manifest_hash {check['manifest_hash']}",
          flush=True)
    models = models_for(args.group, sample)
    pairs = fit.select_equations(models, args.equations)
    model_ids = sorted({m["model_id"] for m, _ in pairs})

    threads_env_preset = "PYTHON_JULIACALL_THREADS" in os.environ
    if threads_env_preset:
        threads_source = "PYTHON_JULIACALL_THREADS preset in environment"
    else:
        n_threads, threads_source = fit.thread_count()
        os.environ["PYTHON_JULIACALL_THREADS"] = str(n_threads)

    dt = weak.grid_dt(np.load(sample / f"{pairs[0][0]['model_id']}.npz")["t"], args.m)
    obj = objective_record(args.m, args.h, dt)
    meta = {
        "command": " ".join([".venv/bin/python -m srcontrol.perturb_d_weak_fit fit"] + list(argv)),
        "status": "starting",
        "manifest_hash": manifest_hash,
        "models_manifest_hash": check["manifest_hash"],
        "candidates_gate_sha256": candidates_gate_sha256(),
        "config": {"path": fit.rel(config_path), "sha256_canonical_json": fit.config_hash(config),
                   "sha256_file": hashlib.sha256(config_bytes).hexdigest(), "content": config},
        "random_state": int(args.random_state),
        "random_state_source": "--random-state",
        "pysr_params_used": params,
        "pysr_params_added": {"loss_function": obj["name"] + " (see objective)"},
        "fit_call": "PySRRegressor(**pysr_params_used, loss_function, output_directory, "
                    "run_id).fit(X, y, weights=weights)",
        "objective": obj,
        "weak": {"M": args.m, "N": args.n, "H": args.h, "norm": NORM,
                 "config_id": weak.config_name(args.m, args.n, args.h),
                 "K": args.m - 1, "centers_per_replicate": weak.n_centers(args.m, args.h),
                 "rows_per_equation": args.n * (args.m - 1),
                 "weak_rows_per_equation": args.n * weak.n_centers(args.m, args.h),
                 "module": "srcontrol/perturb_d_weak.py",
                 "module_sha256": sha256_file(REPO_ROOT / "srcontrol/perturb_d_weak.py"),
                 "fit_module_sha256": sha256_file(Path(__file__))},
        "sample": {
            "path": fit.rel(sample), "seed": sample_meta["seed"], "P": sample_meta["P"],
            "N": args.n, "N_source": sample_meta["N"], "M": args.m,
            "replicates": f"0:{args.n} (first {args.n} of {sample_meta['N']})",
            "manifest_hash": sample_meta["manifest_hash"],
            "per_model": {mid: {k: rec.get(k) for k in ("draws", "failures", "replicates")}
                          for mid, rec in sample_meta.get("models", {}).items()},
        },
        "random_seeds": random_seeds_block(args.m, args.n, args.h, args.seed, args.random_state,
                                           model_ids),
        "equations_requested": [f"{m['model_id']}:{v}" for m, v in pairs],
        "threads": {"PYTHON_JULIACALL_THREADS": os.environ["PYTHON_JULIACALL_THREADS"],
                    "source": threads_source, "preset_in_environment": threads_env_preset,
                    "os_cpu_count": os.cpu_count(),
                    "JULIA_NUM_GC_THREADS": os.environ.get("JULIA_NUM_GC_THREADS")},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pysr": metadata.version("pysr")},
        "timing": {},
        "equations": [],
        "errors": [],
    }
    meta_path = out / "run_meta.json"
    fit.write_json(meta_path, meta)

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
    print(f"pysr {meta['versions']['pysr_module']} SymbolicRegression "
          f"{meta['versions']['SymbolicRegression_jl']} threads "
          f"{meta['threads']['julia_nthreads']} import {import_s:.1f} s", flush=True)

    rng = np.random.default_rng(0)
    Xw = rng.uniform(0.5, 1.5, size=(fit.WARMUP_ROWS, 2))
    yw = Xw[:, 0] * Xw[:, 1]
    t1 = time.perf_counter()
    PySRRegressor(**{**params, "niterations": 1}, output_directory=str(out / "pysr"),
                  run_id="warmup").fit(Xw, yw)
    warmup_s = time.perf_counter() - t1
    warmup_weak_s = warmup_weak(PySRRegressor, params, args.m, args.h, dt, out)
    meta["timing"] = {
        "import_pysr_s": import_s, "warmup_fit_s": warmup_s, "warmup_weak_fit_s": warmup_weak_s,
        "julia_compile_s": import_s + warmup_s + warmup_weak_s,
        "julia_compile_definition": ("import pysr plus the srcontrol.fit warm-up fit plus the "
                                     "weak-objective warm-up fit (each niterations=1)"),
    }
    meta["status"] = "running"
    fit.write_json(meta_path, meta)
    print(f"warm-up {warmup_s:.1f} s + weak warm-up {warmup_weak_s:.1f} s", flush=True)

    for k, (model, variable) in enumerate(pairs, 1):
        mid = model["model_id"]
        key = f"{mid}__{variable}"
        entry = {"model_id": mid, "variable": variable, "hof": f"hof/{key}.json"}
        try:
            inp = weak.pysr_inputs(args.m, args.n, args.seed, mid, variable, args.h, norm=NORM)
            species = inp["species"]
            if species != list(model["dynamic_species"]):
                raise RuntimeError(f"species {species} differ from dynamic_species "
                                   f"{model['dynamic_species']}")
            if sha256_text(inp["loss_function"]) != obj["sha256"]:
                raise RuntimeError("objective string differs from the run's objective")
            X, y, w = inp["X"], inp["y"], inp["weights"]
            if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
                raise RuntimeError("non-finite values in the weak-form inputs")
            names = [f"x{i}" for i in range(len(species))]
            reg = PySRRegressor(**params, loss_function=inp["loss_function"],
                                output_directory=str(out / "pysr"), run_id=key)
            t2 = time.perf_counter()
            reg.fit(X, y, weights=w)
            wall = time.perf_counter() - t2
            hof = fit.hall_of_fame(reg, out / "pysr" / key)
            best_idx = int(reg.get_best().name) if len(reg.equations_) else None
            record = {
                "model_id": mid, "variable": variable, "target_column": species.index(variable),
                "variable_names": dict(zip(names, species)),
                "inputs": species, "rows": int(X.shape[0]),
                "weak_rows": int(w.sum()),
                "sample_shape_RKS": [args.n, args.m - 1, len(species)],
                "weak": {"M": args.m, "N": args.n, "H": args.h, "norm": NORM,
                         "objective": obj["name"], "objective_sha256": obj["sha256"]},
                "random_state": int(args.random_state), "sample_seed": args.seed,
                "wall_time_s": wall,
                "pysr_model_selection": reg.model_selection,
                "pysr_selected_index": best_idx,
                "hall_of_fame": hof,
                "pysr_csv": fit.rel(out / "pysr" / key / "hall_of_fame.csv"),
            }
            fit.write_json(out / "hof" / f"{key}.json", record)
            entry.update({"wall_time_s": wall, "n_front": len(hof), "error": None})
            print(f"[{k}/{len(pairs)}] {mid} {variable}: {wall:.1f} s, front {len(hof)}, "
                  f"min loss {min((float(r['loss']) for r in hof), default=float('nan')):.3g}",
                  flush=True)
        except Exception as exc:
            entry.update({"wall_time_s": None, "n_front": 0, "error": repr(exc),
                          "traceback": traceback.format_exc()})
            meta["errors"].append(f"{mid}:{variable}: {exc!r}")
            print(f"[{k}/{len(pairs)}] {mid} {variable}: ERROR {exc!r}", flush=True)
        meta["equations"].append(entry)
        fit.write_json(meta_path, meta)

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
    fit.write_json(meta_path, meta)
    print(f"fitted {len(walls)}/{len(pairs)}; errors {len(meta['errors'])}; wrote {fit.rel(out)}",
          flush=True)
    return 0 if not meta["errors"] else 1


def run_check_loss(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_weak_fit check-loss")
    parser.add_argument("--config", default="runs/g4/configs/c13.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = fit._under_runs(Path(args.out))
    config = json.loads(Path(args.config).read_text())
    params = {**config["pysr_params"], "timeout_in_seconds": CHECK_TIMEOUT_S, "random_state": 7}
    if "PYTHON_JULIACALL_THREADS" not in os.environ:
        os.environ["PYTHON_JULIACALL_THREADS"] = str(fit.thread_count()[0])
    from pysr import PySRRegressor
    from srcontrol.gap_report import tree_eval

    work = out.parent / (out.stem + "-pysr")
    cases = []
    for m, n, h, group, mid, var in CHECK_CASES:
        inp = weak.pysr_inputs(m, n, 80007, mid, var, h, norm=NORM)
        reg = PySRRegressor(**params, loss_function=inp["loss_function"],
                            output_directory=str(work), run_id=f"m{m}-h{h}-{mid}__{var}")
        reg.fit(inp["X"], inp["y"], weights=inp["weights"])
        hof = fit.hall_of_fame(reg, work / f"m{m}-h{h}-{mid}__{var}")
        K = m - 1
        env = {f"x{i}": inp["X"][:, i] for i in range(inp["X"].shape[1])}
        rows = []
        for r in hof:
            f = tree_eval(r["equation"], env).reshape(n, K)
            ref = weak.numpy_objective(f, inp["y_centers"], inp["t"], m, h)
            loss = float(r["loss"])
            rel = abs(loss - ref) / max(abs(ref), 1e-300)
            rows.append({"complexity": r["complexity"], "equation": r["equation"],
                         "loss_pysr": loss, "loss_numpy": ref, "rel_diff": rel})
        cases.append({"M": m, "N": n, "H": h, "seed": 80007, "group": group, "model_id": mid,
                      "variable": var, "objective": inp["objective_name"],
                      "objective_sha256": sha256_text(inp["loss_function"]),
                      "timeout_in_seconds": CHECK_TIMEOUT_S, "random_state": 7,
                      "n_rows": len(rows), "max_rel_diff": max(x["rel_diff"] for x in rows),
                      "rows": rows})
        print(f"M {m} H {h} {mid}:{var}: {len(rows)} rows, max rel diff "
              f"{cases[-1]['max_rel_diff']:.3e}", flush=True)
    check = verify_models_manifest()
    doc = {"command": ".venv/bin/python -m srcontrol.perturb_d_weak_fit check-loss "
                                     + " ".join(argv),
           "purpose": ("loss PySR reports for each hall-of-fame row (hall_of_fame.csv, float64) "
                       "against the numpy objective mean((F(f) - y)^2) over the centers "
                       "(srcontrol.perturb_d_weak.numpy_objective; f by srcontrol.gap_report."
                       "tree_eval on the stored states)"),
           "manifest_hash": _manifest_hash(), "models_manifest_hash": check["manifest_hash"],
           "fit_module_sha256": sha256_file(Path(__file__)),
           "weak_module_sha256": sha256_file(REPO_ROOT / "srcontrol/perturb_d_weak.py"),
           "tolerance": 1e-9, "max_rel_diff": max(c["max_rel_diff"] for c in cases),
           "pass": all(c["max_rel_diff"] <= 1e-9 for c in cases), "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    fit.write_json(out, doc)
    print(f"pass {doc['pass']}; max rel diff {doc['max_rel_diff']:.3e}; wrote {fit.rel(out)}",
          flush=True)
    return 0 if doc["pass"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("fit", "check-loss"):
        print(__doc__)
        return 2
    return run_fit(argv[1:]) if argv[0] == "fit" else run_check_loss(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
