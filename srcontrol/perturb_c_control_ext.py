"""perturb-c central-difference control samples for named configurations of the declared
configuration order and the extended order.

    .venv/bin/python -m srcontrol.perturb_c_control_ext --ranks 4 5 6 7 8

Takes the entries with the given ranks from runs/perturb-c/control/baseline.json
configuration_order (ranks 1-4) and extended_configuration_order.order (ranks 5+), and
writes for each, exactly as srcontrol.perturb_c_control (imported, not modified):

    runs/perturb-c/control/<config_id>/data/s<seed>/<model_id>.npz, meta.json
    runs/perturb-c/control/<config_id>/level.json

Sample construction is srcontrol.perturb_c_control.generate_sample, unchanged: pilot t and X (first
N replicates), dXdt = central_h1 on the full M-point grid of the sample's own times, then the row-set
slice. This module adds one row set to that module's tables at run time:

    no_t0_thin   t[k::k], X[:, k::k], dXdt[:, k::k] with k = (M - 1) / 400: time indices
                 k, 2k, ..., M-1 (400 per replicate)

and records its own sha256 beside that module's sha256 set. It reads no deposited
equation and imports neither pysr nor roadrunner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Sequence

import srcontrol.perturb_c_control as pcc
from srcontrol.estimate import ESTIMATOR_RANDOMNESS, specs
from srcontrol.gap_report import verify_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIN_TIMES = 400
SCRIPT_FILES = ("srcontrol/perturb_c_control_ext.py",) + pcc.SCRIPT_FILES
_ORIGINAL_ROW_SLICE = pcc.row_slice


def _thin_k(m: int) -> int:
    if (m - 1) % THIN_TIMES:
        raise SystemExit(f"M - 1 = {m - 1} is not a multiple of {THIN_TIMES}")
    return (m - 1) // THIN_TIMES


def install_row_set(m: int) -> None:
    """Point srcontrol.perturb_c_control's row-set tables at no_t0_thin for grid size m."""
    k = _thin_k(m)
    pcc.ROW_SET_RULES["no_t0_thin"] = {
        "rule": f"time indices k, 2k, ..., M-1 of every replicate, k = (M-1)/{THIN_TIMES} = {k} "
                f"({THIN_TIMES} per replicate); time index 0 and the indices between retained "
                "times are removed after the estimate",
        "slice": {"t": f"t[{k}::{k}]", "X": f"X[:, {k}::{k}]", "dXdt": f"dXdt[:, {k}::{k}]"}}
    pcc.row_slice = lambda row_set: (slice(k, None, k) if row_set == "no_t0_thin"
                                     else _ORIGINAL_ROW_SLICE(row_set))


def times_per_replicate(cfg: dict) -> int:
    return {"all": cfg["M"], "no_t0": cfg["M"] - 1, "interior": cfg["M"] - 2,
            "no_t0_thin": THIN_TIMES}[cfg["row_set"]]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_control_ext")
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_control_ext"]
                       + list(sys.argv[1:] if argv is None else argv))
    vm = verify_manifest()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}", flush=True)
    if vm["exit_code"] != 0:
        raise SystemExit("verify_manifest failed")
    hashes = {f: pcc.sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}
    if hashes["runs/g4/configs/c13.json"] != pcc.C13_SHA256:
        raise SystemExit("c13.json sha256 differs from the frozen value")
    baseline_bytes = pcc.BASELINE.read_bytes()
    baseline = json.loads(baseline_bytes)
    order = {c["rank"]: c for c in baseline["configuration_order"]}
    order.update({c["rank"]: c for c in baseline["extended_configuration_order"]["order"]})
    spec = next(s for s in specs() if s["id"] == pcc.SPEC_ID)
    all_models = json.loads(MODELS_PATH.read_text())["models"]

    for rank in args.ranks:
        cfg = order[rank]
        cid = pcc.config_id(cfg)
        if (pcc.CONTROL_DIR / cid / "level.json").exists():
            raise SystemExit(f"{cid}/level.json exists; remove it to regenerate")
        if cfg["row_set"] == "no_t0_thin":
            install_row_set(cfg["M"])
        wanted = set(pcc.RETAINED) | set(cfg["replacement_set"])
        if len(wanted) != 10:
            raise SystemExit(f"{cid}: model set has {len(wanted)} models, expected 10")
        models = [m for m in all_models if m["model_id"] in wanted]
        n_eq = sum(len(m["equations"]) for m in models)
        print(f"{cid}: rank {rank} P {cfg['P']} N {cfg['N']} M {cfg['M']} row set "
              f"{cfg['row_set']}; {len(models)} models, {n_eq} equations", flush=True)
        samples = {f"s{seed}": pcc.generate_sample(cfg, cid, seed, models, spec, vm, hashes,
                                                   command)
                   for seed in pcc.ROOT_SEEDS}
        level = {
            "axis": "control", "level_name": cid, "config_id": cid,
            "pilot_config": cfg["config"], "baseline_rank": rank,
            "order_source": ("baseline.json configuration_order" if rank <= 4 else
                             "baseline.json extended_configuration_order"),
            "P": cfg["P"], "N": cfg["N"], "M": cfg["M"],
            "row_set": {"name": cfg["row_set"], **pcc.ROW_SET_RULES[cfg["row_set"]]},
            "times_per_replicate": times_per_replicate(cfg),
            "rows_per_equation": cfg["rows_per_equation"],
            "estimator": {"id": spec["id"], "family": spec["family"],
                          "subfamily": spec["subfamily"], "params": dict(spec["params"]),
                          "module": "srcontrol/estimate.py",
                          "grid": f"the full {cfg['M']}-point grid of the sample's own times; "
                                  "the row-set slice is applied to its output",
                          "random_component": ESTIMATOR_RANDOMNESS},
            "replacement_set": list(cfg["replacement_set"]), "retained": list(pcc.RETAINED),
            "model_list": [m["model_id"] for m in models],
            "models": [{"model_id": m["model_id"], "stratum": m["stratum"],
                        "dynamic_species": m["dynamic_species"],
                        "equations": len(m["equations"])} for m in models],
            "equations": n_eq,
            "equation_list": [f"{m['model_id']}:{eq['variable']}" for m in models
                              for eq in m["equations"]],
            "root_seeds": list(pcc.ROOT_SEEDS), "samples": samples,
            "baseline": {"path": pcc.rel(pcc.BASELINE),
                         "sha256": hashlib.sha256(baseline_bytes).hexdigest()},
            "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
            "sha256": hashes, "command": command,
        }
        pcc.write_json(pcc.CONTROL_DIR / cid / "level.json", level)
        print(f"wrote {pcc.rel(pcc.CONTROL_DIR / cid / 'level.json')}", flush=True)
        pcc.row_slice = _ORIGINAL_ROW_SLICE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
