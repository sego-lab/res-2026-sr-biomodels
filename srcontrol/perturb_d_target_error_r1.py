"""perturb-d: target error and residual structure statistics for the 24 configurations added to the
screen (listed in runs/perturb-d/screen/generation-r1.json).

    .venv/bin/python -m srcontrol.perturb_d_target_error_r1

srcontrol.perturb_d_target_error is imported unchanged and its process_new_config is called for
each configuration whose status is "new" in runs/perturb-d/screen/generation-r1.json (expected
24). Its main() is not used: its --only option selects from generation.json (164 names, which do
not include the 24).

Per configuration it writes <config>/target_error.json, <config>/data-bm/target_error.json and
<config>/target_error_structure.json (111 pairs).

Data provenance: data/verify_manifest.py and srcontrol.perturb_c_models_pin.verify() run before the
first and after the last configuration. Script sha256: script_sha256 in every output is the
sha256 of the target-error modules (srcontrol.perturb_d_target_error.sha256_map) plus this wrapper. Reads deposited_rhs for the threshold
calibration and the reported statistics only. Imports neither pysr nor
roadrunner.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Sequence

import srcontrol.perturb_d_target_error as te

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

WRAPPER = "srcontrol/perturb_d_target_error_r1.py"
GEN_R1 = te.SCREEN_ROOT / "generation-r1.json"
N_EXPECTED = 24


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        raise SystemExit("no arguments are accepted")
    command = ".venv/bin/python -m srcontrol.perturb_d_target_error_r1"
    current = te.sha256_map()
    gen = json.loads(GEN_R1.read_text())
    names = [r["config_id"] for r in gen["configurations"] if r["status"] == "new"]
    if len(names) != N_EXPECTED:
        raise SystemExit(f"{len(names)} new configurations in generation-r1.json, expected "
                         f"{N_EXPECTED}")
    vm, mm = te.verify_manifests()
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
          flush=True)
    hashes = dict(current)
    hashes[WRAPPER] = te.sha256_file(te.REPO_ROOT / WRAPPER)
    for i, name in enumerate(names, 1):
        pooled = te.process_new_config(name, vm, mm, hashes, command)
        print(f"[{i}/{len(names)}] {name}: median e {pooled['median_e']:.3e} "
              f"e<=0.05 {pooled['count_e_le_0.05']}/{pooled['n']} "
              f"lag1<0 {pooled['count_lag1_neg']}/{pooled['count_lag1_available']}", flush=True)
    vm2, mm2 = te.verify_manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    if te.sha256_map() != current:
        raise SystemExit("a target-error module changed during the run")
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    print(f"done: {len(names)} configurations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
