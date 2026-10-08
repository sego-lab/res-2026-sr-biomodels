"""perturb-c raw samples (t, X, roadrunner dXdt) for the gated BioModels candidates.

    .venv/bin/python -m srcontrol.perturb_c_bm_synth --P 25 --M 401 [--seeds 80007 80008 80009]

The perturb-c pilot sample generator (srcontrol.perturb_c_synth, not modified) takes its model
records from data/models.json. This module applies the same protocol to the models that passed the
integration gate (srcontrol.perturb_c_candidates_gate), taking each model record from runs/perturb-c/models/candidates_gate.json
(models[<id>].models_json_record) instead:

  - IC multiplier (1 + u), u ~ U(-P/100, P/100) per species per draw; times numpy.linspace(0, stop,
    M) with stop = the record's user-confirmed horizon; roadrunner rates at each sampled state;
    a failed draw is replaced up to 10 x N draws per model (srcontrol.synth.generate_model's
    protocol, run by srcontrol.perturb_c_candidates_gate.draw_trajectories on a
    CandidateSimulator; both imported unchanged).
  - CandidateSimulator removes, in memory only, an SBML initial assignment on a dynamic species
    (BIOMD0000001012 B_cell_progenitors; BIOMD0000000838 A and T), so that a drawn initial value can
    be set; the pinned SBML files are not modified. The removed ids are recorded per model.
  - Draw stream: srcontrol.perturb_c_synth's rule, extended: numpy.random.SeedSequence(seed)
    .spawn(27); children 0-19 remain the data/models.json models in file order (a child's identity
    is (entropy, spawn_key=(i,)), independent of the spawn count), and child 20 + i belongs to the
    i-th model of candidates_gate.json 'order'. Model draws from numpy.random.default_rng(child).

Writes runs/perturb-c/control/bm-screen/samples/p<P>-n<N>-m<M>-s<seed>/<model_id>.npz (t, X, dXdt,
species) and meta.json in the layout of the pilot samples. Provenance: data/verify_manifest.py exit 0
and the runs/perturb-c/models/ manifest verified before and after; both hashes in meta.json; root
seed and child spawn key per model; sha256 of the sources used. Must not import pysr.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import roadrunner

from srcontrol.perturb_c_candidates_gate import CandidateSimulator, draw_trajectories
from srcontrol.perturb_c_models_pin import MODELS_DIR, verify as verify_models_manifest
from srcontrol.perturb_c_synth import source_hashes, verify_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.synth import DRAW_CAP_FACTOR, _clean

assert "pysr" not in sys.modules

GATE = MODELS_DIR / "candidates_gate.json"
OUT_ROOT = REPO_ROOT / "runs" / "perturb-c" / "control" / "bm-screen" / "samples"
BASE_INDEX = 20
SPAWN_COUNT = 27
SOURCES = ["srcontrol/perturb_c_bm_synth.py", "srcontrol/perturb_c_candidates_gate.py",
           "srcontrol/perturb_c_models_pin.py", "srcontrol/perturb_c_synth.py",
           "srcontrol/synth.py", "srcontrol/recovery.py"]


def sample_dir(p: float, n: int, m: int, seed: int) -> Path:
    return OUT_ROOT / f"p{int(p)}-n{n}-m{m}-s{seed}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_bm_synth")
    ap.add_argument("--P", type=float, required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[80007, 80008, 80009])
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_bm_synth"]
                       + list(sys.argv[1:] if argv is None else argv))

    vm = verify_manifest()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}", flush=True)
    if vm["exit_code"] != 0:
        raise SystemExit("data/verify_manifest.py failed")
    mm = verify_models_manifest()
    print(f"models manifest exit {mm['exit_code']} manifest_hash {mm['manifest_hash']}", flush=True)
    if mm["exit_code"] != 0:
        raise SystemExit(f"models manifest failed: {mm['problems']}")
    n_models_json = len(json.loads(MODELS_PATH.read_text())["models"])
    if n_models_json != BASE_INDEX:
        raise SystemExit(f"data/models.json has {n_models_json} models, expected {BASE_INDEX}")
    gate = json.loads(GATE.read_text())
    order = list(gate["order"])
    if BASE_INDEX + len(order) != SPAWN_COUNT:
        raise SystemExit(f"candidate order has {len(order)} models, expected 7")
    passed = [m for m in order if m in gate["pass"]]
    hashes = source_hashes(SOURCES)

    for seed in args.seeds:
        out = sample_dir(args.P, args.N, args.M, seed)
        if (out / "meta.json").exists():
            raise SystemExit(f"{out}/meta.json exists; remove it to regenerate")
        out.mkdir(parents=True, exist_ok=True)
        children = np.random.SeedSequence(seed).spawn(SPAWN_COUNT)
        per_model = {}
        for mid in passed:
            i = order.index(mid)
            child = children[BASE_INDEX + i]
            record = gate["models"][mid]["models_json_record"]
            sim = CandidateSimulator(record)          # keeps its RoadRunner alive (roadrunner 2.10.0 segfault)
            rec, X, D = draw_trajectories(sim, record["stop"], args.P, args.N, args.M,
                                          np.random.default_rng(child))
            t = np.linspace(0.0, float(record["stop"]), args.M)
            species = list(sim.species)
            if species != list(record["dynamic_species"]):
                raise SystemExit(f"{mid}: species {species} differ from dynamic_species")
            np.savez(out / f"{mid}.npz", t=t, X=X, dXdt=D,
                     species=np.array(species, dtype=np.str_))
            per_model[mid] = {
                "stop": float(record["stop"]), "species": species,
                "species_units": ["amount" if a else "concentration" for a in sim.amount],
                "sbml_initial_values": sim.base.tolist(),
                "draws": rec["draws"], "failures": rec["failures"],
                "replicates": rec["replicates"], "shortfall": args.N - rec["replicates"],
                "draw_cap": rec["draw_cap"], "failure_reasons": rec["failure_reasons"],
                "removed_initial_assignments_in_memory": list(sim.removed_initial_assignments),
                "candidates_gate_order_index": i, "stratum": record["stratum"],
                "seed": {"root": seed, "entropy": child.entropy,
                         "spawn_key": list(child.spawn_key), "bit_generator": "PCG64"},
                "sbml_path": record["sbml_path"], "sbml_sha256": record["sha256"],
            }
            print(f"s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} replicates "
                  f"{rec['replicates']} removed_IA {sim.removed_initial_assignments}", flush=True)
            del sim
        mm_after = verify_models_manifest()
        if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
            raise SystemExit("models manifest changed or failed after simulation")
        meta = {
            "command": command, "models_requested": passed,
            "P": args.P, "N": args.N, "M": args.M, "seed": seed,
            "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "models_manifest_hash": mm_after["manifest_hash"],
            "models_manifest_verify_exit_code": mm_after["exit_code"],
            "candidates_gate": {"path": "runs/perturb-c/models/candidates_gate.json",
                                "sha256": hashlib.sha256(GATE.read_bytes()).hexdigest()},
            "roadrunner_version": roadrunner.__version__, "numpy_version": np.__version__,
            "source_sha256": hashes,
            "seed_derivation": ("numpy.random.SeedSequence(seed).spawn(27); children 0-19 are the "
                                "data/models.json models in file order (srcontrol.perturb_c_synth "
                                "rule, unchanged identities); child 20 + i belongs to the i-th "
                                "model of candidates_gate.json 'order'; each draw takes "
                                "rng.uniform(-P/100, P/100, size=S) from default_rng(child)"),
            "protocol": {
                "initial_conditions": "SBML initial value * (1 + u), u ~ Uniform(-P/100, P/100) "
                                      "per species per draw; zero stays zero",
                "times": "numpy.linspace(0, stop, M), stop = user-confirmed horizon "
                         "(candidates_gate.json models_json_record.stop)",
                "targets": "roadrunner getRatesOfChangeNamedArray at each sampled state "
                           "(srcontrol.synth.ModelSimulator.rates)",
                "draw_cap": f"{DRAW_CAP_FACTOR} x N draws per model",
                "failure": "any RuntimeError from simulate counts as a failed draw",
                "initial_assignments": "removed in memory on the roadrunner instance for dynamic "
                                       "species (CandidateSimulator); pinned SBML unchanged",
            },
            "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)"},
            "models": per_model,
        }
        (out / "meta.json").write_text(json.dumps(_clean(meta), indent=2) + "\n")
        print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
