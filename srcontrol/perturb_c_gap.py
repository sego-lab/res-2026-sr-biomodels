"""perturb-c gap-report wrapper: srcontrol.gap_report pooled mode, unchanged, over the perturb-c
10-model set.

    .venv/bin/python -m srcontrol.perturb_c_gap --pooled-score <pooled_score.json> \\
        --out <path under runs/> [--thresholds <target_error.json>] [--thresholds-key-by-seed] \\
        [--level-target-error <target_error.json>] [--multiple-conditions] [--bm]

srcontrol.pooled_gap.run_pooled builds its model list as
[m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"], MODELS_PATH being
data/models.json (srcontrol.recovery). At a perturb-c level that list holds the four replaced
stratum A models (BIOMD0000000003, 079, 114, 216), which pooled_score.json does not hold, so the
rebuilt-front check fails; it omits BIOMD0000000891 and 897 (stratum B), and it cannot hold
BIOMD0000001047 and 900 (BioModels, not in data/models.json).

Mechanism. For this process only, the module global srcontrol.pooled_gap.MODELS_PATH (read by
run_pooled at call time, and by nothing else in pooled mode) is replaced by an object whose
read_text() returns {"models": [...]} holding:
  default  the 8 data/models.json records of the perturb-c set (DATA_SET), in data/models.json
           order: BIOMD0000000156, 229, 275, 292, 413, 1023 (stratum A), 891, 897 (stratum B);
  --bm     the gate-passed candidate records runs/perturb-c/models/candidates_gate.json
           models[<id>].models_json_record of BIOMD0000001047 and 900 (BM_SET), in
           candidates_gate.json 'order'.
Each served record is a copy of its source record with one field changed: 'stratum' is set to "A"
so that run_pooled's stratum filter keeps it. No other reader in the pooled path reads 'stratum'
(srcontrol.pooled_gap reads it at the filter only; the srcontrol.gap_report functions it calls,
srcontrol.identifiability.assess_equation, srcontrol.pool.load_front and
srcontrol.score.target_variance take the record as an argument and do not read it). The source
stratum of each record is recorded in the output. srcontrol.gap_report.main is then called with the
arguments unchanged (--bm removed). Nothing else is replaced: the rebuilt-front check, D1-D5,
classify, --thresholds, --thresholds-key-by-seed, --level-target-error and --multiple-conditions are
gap_report's own. Only pooled mode is accepted (--pooled-score is required): gap_report's
non-pooled mode reads srcontrol.gap_report.MODELS_PATH, which this wrapper does not replace.

With --bm the runs/perturb-c/models/ manifest is verified first (srcontrol.perturb_c_models_pin
.verify); the wrapper exits 1 if it fails. After gap_report writes <out>, the wrapper adds one key,
"perturb_c_gap", recording this module's sha256, the model-record source per model and, with --bm,
the models manifest hash and the candidates_gate.json sha256. This module imports neither pysr nor
roadrunner.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.gap_report as gr
import srcontrol.pooled_gap as pg
from srcontrol.perturb_c_models_pin import MODELS_DIR
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT

CANDIDATES_GATE = MODELS_DIR / "candidates_gate.json"
DATA_SET = ("BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
            "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897")
BM_SET = ("BIOMD0000001047", "BIOMD0000000900")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


class ModelsSource:
    """Stands in for srcontrol.pooled_gap.MODELS_PATH; run_pooled calls read_text() only."""

    def __init__(self, records: list[dict]):
        self._text = json.dumps({"models": records})

    def read_text(self, *args, **kwargs) -> str:
        return self._text


def _served(record: dict) -> dict:
    """A copy of record with 'stratum' set to "A" (run_pooled's filter); nothing else changes."""
    out = copy.deepcopy(record)
    out["stratum"] = "A"
    return out


def data_records() -> tuple[list[dict], dict]:
    """The DATA_SET records of data/models.json, in its order, and their source per model."""
    models = json.loads(Path(MODELS_PATH).read_text())["models"]
    idx = {m["model_id"]: i for i, m in enumerate(models)}
    missing = [mid for mid in DATA_SET if mid not in idx]
    if missing:
        raise SystemExit(f"data/models.json: perturb-c model id(s) not found: {missing}")
    chosen = sorted(DATA_SET, key=idx.get)
    source = {mid: {"source": f"data/models.json models[{idx[mid]}]",
                    "source_stratum": models[idx[mid]]["stratum"],
                    "served_changes": {"stratum": "A"}} for mid in chosen}
    return [_served(models[idx[mid]]) for mid in chosen], source


def bm_records() -> tuple[list[dict], dict]:
    """The BM_SET gate-passed candidate records, in candidates_gate.json 'order'."""
    gate = json.loads(CANDIDATES_GATE.read_text())
    passed = set(gate["pass"])
    unknown = [mid for mid in BM_SET if mid not in passed]
    if unknown:
        raise SystemExit(f"{_rel(CANDIDATES_GATE)}: not gate-passed candidate id(s): {unknown}")
    chosen = [mid for mid in gate["order"] if mid in BM_SET]
    source = {}
    for mid in chosen:
        rec = gate["models"][mid]["models_json_record"]
        if rec["model_id"] != mid:
            raise SystemExit(f"{_rel(CANDIDATES_GATE)}: models[{mid}].models_json_record has "
                             f"model_id {rec['model_id']}")
        source[mid] = {"source": f"{_rel(CANDIDATES_GATE)} models[{mid}].models_json_record",
                       "source_stratum": rec["stratum"], "served_changes": {"stratum": "A"}}
    return [_served(gate["models"][mid]["models_json_record"]) for mid in chosen], source


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    bm = "--bm" in args
    args = [a for a in args if a != "--bm"]
    if "--pooled-score" not in args and not any(a.startswith("--pooled-score=") for a in args):
        raise SystemExit("srcontrol.perturb_c_gap: --pooled-score is required (pooled mode only)")
    check = None
    if bm:
        check = verify_models_manifest()
        if check["exit_code"] != 0:
            print(f"runs/perturb-c/models/ manifest check failed: {check['problems']}",
                  file=sys.stderr, flush=True)
            return 1
        print(f"models_manifest_hash {check['manifest_hash']}", flush=True)
        records, source = bm_records()
    else:
        records, source = data_records()
    pg.MODELS_PATH = ModelsSource(records)
    rc = gr.main(args)
    out_arg = None
    for i, a in enumerate(args):
        if a == "--out" and i + 1 < len(args):
            out_arg = args[i + 1]
        elif a.startswith("--out="):
            out_arg = a.split("=", 1)[1]
    if rc == 0 and out_arg is not None:
        out = (Path(out_arg) if Path(out_arg).is_absolute() else Path.cwd() / out_arg).resolve()
        doc = json.loads(out.read_text())
        rec = {
            "wrapper": "srcontrol/perturb_c_gap.py",
            "wrapper_sha256": _sha(Path(__file__)),
            "mode": "bm" if bm else "data",
            "mechanism": "srcontrol.pooled_gap.MODELS_PATH replaced, for this process only, by an "
                         "object whose read_text() returns the served records; each served record "
                         "is its source record with 'stratum' set to \"A\" (run_pooled's filter); "
                         "srcontrol.gap_report.main called with the arguments unchanged",
            "models": [r["model_id"] for r in records],
            "model_record_source": source,
        }
        if bm:
            rec["models_manifest_hash"] = check["manifest_hash"]
            rec["candidates_gate_json"] = _rel(CANDIDATES_GATE)
            rec["candidates_gate_sha256"] = _sha(CANDIDATES_GATE)
        else:
            rec["data_models_json_sha256"] = _sha(Path(MODELS_PATH))
        doc["perturb_c_gap"] = rec
        out.write_text(json.dumps(doc, indent=2) + "\n")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
