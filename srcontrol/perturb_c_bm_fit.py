"""perturb-c fit wrapper: srcontrol.fit, unchanged, over the BioModels candidate models present
in a data-bm sample directory.

    .venv/bin/python -m srcontrol.perturb_c_bm_fit --config runs/g4/configs/c13.json \\
        --sample runs/perturb-c/control/<config_id>/data-bm/s<seed> [--random-state <int>] \\
        [--equations <model_id>[:<variable>] ...] [--out <run dir under runs/>]

srcontrol.fit selects the stratum A models of data/models.json (srcontrol.fit.stratum_a_models),
and srcontrol.perturb_c_fit selects data/models.json entries only; neither can read the
candidate records. This wrapper replaces srcontrol.fit.stratum_a_models, for this process only, by
a function returning the candidate model records
(runs/perturb-c/models/candidates_gate.json models[<id>].models_json_record, gate-passed models
only) of the models whose <model_id>.npz is present in the --sample directory, in
candidates_gate.json 'order', and then calls srcontrol.fit.main with the arguments unchanged.
Nothing else in srcontrol.fit is replaced: the c13 search, the warm-up, the hall-of-fame record and
run_meta.json (manifest_hash of data/ included) are srcontrol.fit's own. srcontrol.fit reads from a
record only model_id, dynamic_species and equations[].variable; deposited_rhs is never read.

Before fitting, the runs/perturb-c/models/ manifest is verified (srcontrol.perturb_c_models_pin
.verify); the wrapper exits 1 if it fails. It prints 'models_manifest_hash <hex>' and
'candidates_gate_sha256 <hex>' for the caller to record.

Equation order within the fit is srcontrol.fit.select_equations over that model list:
candidates_gate.json 'order', then each record's equations[] order.

This module imports pysr only through srcontrol.fit.main and never imports roadrunner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.fit as fit
from srcontrol.perturb_c_models_pin import MODELS_DIR
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest

CANDIDATES_GATE = MODELS_DIR / "candidates_gate.json"
SELECTION_RULE = ("the candidates_gate.json models[<id>].models_json_record entries of gate-passed "
                  "models whose <model_id>.npz is present in the --sample directory, in "
                  "candidates_gate.json 'order'; equations in each record's equations[] order "
                  "(srcontrol.fit.select_equations)")


def candidates_gate_sha256() -> str:
    return hashlib.sha256(CANDIDATES_GATE.read_bytes()).hexdigest()


def candidate_models_in_sample(sample: Path) -> list[dict]:
    """Candidate model records whose npz is present in `sample`, in candidates_gate.json order."""
    sample = Path(sample)
    gate = json.loads(CANDIDATES_GATE.read_text())
    passed = set(gate["pass"])
    records = {mid: gate["models"][mid]["models_json_record"]
               for mid in gate["order"] if mid in passed}
    present = {p.stem for p in sample.glob("*.npz")}
    unknown = sorted(present - set(records))
    if unknown:
        raise SystemExit(f"{sample}: npz files for models absent from the gate-passed candidate "
                         f"records: {unknown}")
    selected = [records[mid] for mid in gate["order"] if mid in present and mid in records]
    if not selected:
        raise SystemExit(f"{sample}: no candidate model npz found")
    return selected


def selected_pairs(sample: Path, tokens: Sequence[str] | None = None) -> list[str]:
    """'<model_id>:<variable>' list this wrapper would fit, without fitting (no pysr import)."""
    return [f"{m['model_id']}:{v}"
            for m, v in fit.select_equations(candidate_models_in_sample(sample), tokens)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sample")
    known, _ = parser.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if known.sample is None:
        return fit.main(argv)                     # srcontrol.fit reports the missing argument
    check = verify_models_manifest()
    if check["exit_code"] != 0:
        print(f"runs/perturb-c/models/ manifest check failed: {check['problems']}",
              file=sys.stderr, flush=True)
        return 1
    print(f"models_manifest_hash {check['manifest_hash']}", flush=True)
    print(f"candidates_gate_sha256 {candidates_gate_sha256()}", flush=True)
    sample = Path(known.sample)
    fit.stratum_a_models = lambda: candidate_models_in_sample(sample)
    return fit.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
