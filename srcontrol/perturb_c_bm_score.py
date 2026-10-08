"""perturb-c scoring wrapper: srcontrol.pooled_score, unchanged, over BioModels candidate models.

    .venv/bin/python -m srcontrol.perturb_c_bm_score --pool <runs of s80007> --pool <s80008> \\
        --pool <s80009> --out <dir under runs/> --thresholds <config>/data-bm/target_error.json \\
        --selection-rule relative --k 1.0 --thresholds-key-by-seed --models <candidate ids>

srcontrol.pooled_score.select_models resolves --models against data/models.json only; the BioModels
candidates are not in data/models.json. This wrapper replaces
srcontrol.pooled_score.select_models, for this process only, by a function returning the candidate
model records (runs/perturb-c/models/candidates_gate.json models[<id>].models_json_record,
gate-passed models only) of the ids named by --models, in candidates_gate.json 'order'; an id that
is not a gate-passed candidate is an error. It then calls srcontrol.pooled_score.main with the
arguments unchanged. Nothing else is replaced: pooling, selection (relative, k), output step at
TAU_L, the README scorer against the record's deposited_rhs, the false-positive check and the
thresholds handling are pooled_score's own.

Before scoring, the runs/perturb-c/models/ manifest is verified (srcontrol.perturb_c_models_pin
.verify); the wrapper exits 1 if it fails. After pooled_score writes <out>/pooled_score.json, the
wrapper adds one key, "perturb_c_bm_score", recording the models manifest hash, the
candidates_gate.json sha256 and this module's sha256. This module imports neither pysr nor
roadrunner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.pooled_score as ps
from srcontrol.perturb_c_models_pin import MODELS_DIR
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest

CANDIDATES_GATE = MODELS_DIR / "candidates_gate.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_models(model_ids: "list[str] | None") -> list[dict]:
    """Gate-passed candidate records named by model_ids, in candidates_gate.json order."""
    if not model_ids:
        raise SystemExit("--models is required (candidate model ids)")
    gate = json.loads(CANDIDATES_GATE.read_text())
    passed = set(gate["pass"])
    unknown = [i for i in model_ids if i not in passed]
    if unknown:
        raise SystemExit(f"--models: not gate-passed candidate id(s): {unknown}")
    wanted = set(model_ids)
    return [gate["models"][mid]["models_json_record"] for mid in gate["order"] if mid in wanted]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out")
    known, _ = parser.parse_known_args(args)
    check = verify_models_manifest()
    if check["exit_code"] != 0:
        print(f"runs/perturb-c/models/ manifest check failed: {check['problems']}",
              file=sys.stderr, flush=True)
        return 1
    print(f"models_manifest_hash {check['manifest_hash']}", flush=True)
    ps.select_models = candidate_models
    rc = ps.main(args)
    if rc == 0 and known.out is not None:
        out = ps._resolve_out(known.out) / ps.JSON_NAME
        doc = json.loads(out.read_text())
        doc["perturb_c_bm_score"] = {
            "models_manifest_hash": check["manifest_hash"],
            "candidates_gate_json": str(CANDIDATES_GATE.relative_to(ps.REPO_ROOT)),
            "candidates_gate_sha256": _sha(CANDIDATES_GATE),
            "wrapper_sha256": _sha(Path(__file__)),
            "model_record_source": "candidates_gate.json models[<id>].models_json_record",
        }
        out.write_text(json.dumps(doc, indent=2) + "\n")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
