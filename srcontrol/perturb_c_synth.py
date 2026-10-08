"""perturb-c sample generator for an arbitrary list of data/models.json models.

    .venv/bin/python -m srcontrol.perturb_c_synth --models <model_id ...> --P <percent> \\
        --N <replicates> --M <times> --seed <int> --out <dir under runs/perturb-c/>

Reuses srcontrol.synth.ModelSimulator, generate_model and discrepancy unchanged (srcontrol/synth.py
is frozen). The protocol is srcontrol.synth's: IC multiplier (1 + u), u ~ U(-P/100, P/100) per
species per draw; times numpy.linspace(0, stop, M) with stop from data/models.json; roadrunner
rates at each sampled state; failed draws replaced up to 10 x N per model; any integration error
counts as a failure.

Draw stream: numpy.random.SeedSequence(seed).spawn(20); child i belongs to the i-th model of
data/models.json models[] in file order. Stratum A occupies indices 0-9, so every stratum A model
keeps the child it has in srcontrol.synth's spawn(10) (a spawned child's identity is
(entropy, spawn_key=(i,)), independent of the spawn count). Model i draws from
numpy.random.default_rng(child i).

Output: <out>/<model_id>.npz (t, X, dXdt, species), exactly as srcontrol.synth, and
<out>/meta.json. This module must not import pysr (JIT conflict with roadrunner).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import roadrunner

from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.synth import (DATA_DIR, DISCREPANCY_THRESHOLD, DRAW_CAP_FACTOR, _clean,
                             discrepancy, generate_model)

SPAWN_COUNT = 20
OUT_ROOT = REPO_ROOT / "runs" / "perturb-c"
VERIFY_MANIFEST = REPO_ROOT / "data" / "verify_manifest.py"
SOURCE_FILES = ["srcontrol/perturb_c_synth.py", "srcontrol/synth.py", "srcontrol/recovery.py"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(files: Sequence[str] = SOURCE_FILES) -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in files}


def verify_manifest() -> dict:
    """Run data/verify_manifest.py; return its exit code and manifest_hash (None if absent)."""
    proc = subprocess.run([sys.executable, "-B", str(VERIFY_MANIFEST)], cwd=REPO_ROOT,
                          capture_output=True, text=True)
    match = re.search(r"manifest_hash ([0-9a-f]{64})", proc.stdout)
    return {"exit_code": proc.returncode, "manifest_hash": match.group(1) if match else None,
            "output": (proc.stdout + proc.stderr).strip()}


def all_models() -> list[dict]:
    return json.loads(MODELS_PATH.read_text())["models"]


def resolve_out(out: str) -> Path:
    path = Path(out) if Path(out).is_absolute() else Path.cwd() / out
    path = path.resolve()
    root = OUT_ROOT.resolve()
    if root != path and root not in path.parents:
        raise SystemExit(f"--out must be under {root}; got {path}")
    return path


def integrator_record(model: dict) -> dict:
    # Keep the RoadRunner referenced while its integrator is read (a temporary crashes).
    probe = roadrunner.RoadRunner(str(DATA_DIR / model["sbml_path"]))
    integrator = probe.getIntegrator()
    record = {
        "name": integrator.getName(),
        "settings": {k: integrator.getValue(k) for k in integrator.getSettings()},
        "changed_from_default": False,
    }
    del integrator, probe
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_synth",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help="model_id values")
    parser.add_argument("--P", type=float, required=True, help="percent perturbation, 0 <= P < 100")
    parser.add_argument("--N", type=int, required=True, help="replicates per model")
    parser.add_argument("--M", type=int, required=True, help="measurement times on [0, stop]")
    parser.add_argument("--seed", type=int, required=True, help="root seed")
    parser.add_argument("--out", required=True, help="output directory under runs/perturb-c/")
    args = parser.parse_args(argv)
    if not 0 <= args.P < 100:
        parser.error("P must satisfy 0 <= P < 100")
    if args.N < 1 or args.M < 2:
        parser.error("N >= 1 and M >= 2 are required")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    out = resolve_out(args.out)

    manifest = verify_manifest()
    print(f"verify_manifest exit {manifest['exit_code']} manifest_hash {manifest['manifest_hash']}")
    if manifest["exit_code"] != 0:
        sys.stderr.write(manifest["output"] + "\n")
        raise SystemExit("data/verify_manifest.py failed")

    models = all_models()
    if len(models) != SPAWN_COUNT:
        raise SystemExit(f"expected {SPAWN_COUNT} models in data/models.json, found {len(models)}")
    index = {m["model_id"]: i for i, m in enumerate(models)}
    unknown = [mid for mid in args.models if mid not in index]
    if unknown:
        raise SystemExit(f"model_id not in data/models.json: {unknown}")
    if len(set(args.models)) != len(args.models):
        raise SystemExit("duplicate model_id in --models")

    children = np.random.SeedSequence(args.seed).spawn(SPAWN_COUNT)
    out.mkdir(parents=True, exist_ok=True)

    per_model = {}
    for mid in args.models:
        i = index[mid]
        model, child = models[i], children[i]
        integ = integrator_record(model)
        rng = np.random.default_rng(child)
        record, t, X, dXdt = generate_model(model, args.P, args.N, args.M, rng)
        rows = discrepancy(model, record["species"], X, dXdt)
        record["models_json_index"] = i
        record["stratum"] = model["stratum"]
        record["seed"] = {"root": args.seed, "entropy": child.entropy,
                          "spawn_key": list(child.spawn_key), "bit_generator": "PCG64"}
        record["integrator"] = integ
        record["discrepancy"] = rows
        per_model[mid] = record
        np.savez(out / f"{mid}.npz", t=t, X=X, dXdt=dXdt,
                 species=np.array(record["species"], dtype=np.str_))
        worst = max((r["max_rel"] for r in rows if r["max_rel"] is not None), default=None)
        print(f"{mid}: draws {record['draws']} failures {record['failures']} "
              f"replicates {record['replicates']} max_rel_discrepancy {worst}")

    meta = {
        "command": " ".join([".venv/bin/python -m srcontrol.perturb_c_synth"] + list(
            sys.argv[1:] if argv is None else argv)),
        "models_requested": list(args.models),
        "P": args.P,
        "N": args.N,
        "M": args.M,
        "seed": args.seed,
        "manifest_hash": manifest["manifest_hash"],
        "verify_manifest_exit_code": manifest["exit_code"],
        "roadrunner_version": roadrunner.__version__,
        "numpy_version": np.__version__,
        "source_sha256": source_hashes(),
        "seed_derivation": ("numpy.random.SeedSequence(seed).spawn(20); child i belongs to the "
                            "i-th model of data/models.json models[] in file order (stratum A at "
                            "0-9 keeps its srcontrol.synth spawn(10) child); each draw takes "
                            "rng.uniform(-P/100, P/100, size=S) from default_rng(child i); draw "
                            "indices in kept_draw_indices/failed_draw_indices count from 0"),
        "protocol": {
            "initial_conditions": "SBML initial value * (1 + u), u ~ Uniform(-P/100, P/100) per "
                                  "species per draw; zero stays zero",
            "times": "numpy.linspace(0, stop, M), stop from data/models.json",
            "targets": "roadrunner getRatesOfChangeNamedArray at each sampled state set explicitly "
                       "(srcontrol.synth.ModelSimulator.rates)",
            "draw_cap": f"{DRAW_CAP_FACTOR} x N draws per model",
            "failure": "any RuntimeError from simulate (integration error, non-finite state, "
                       "time or initial-state mismatch) counts as a failed draw",
        },
        "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)"},
        "synth_discrepancy_threshold": DISCREPANCY_THRESHOLD,
        "models": per_model,
    }
    (out / "meta.json").write_text(json.dumps(_clean(meta), indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
