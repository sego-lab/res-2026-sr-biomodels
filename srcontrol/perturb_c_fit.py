"""perturb-c fit wrapper: srcontrol.fit, unchanged, over the models present in the sample.

    .venv/bin/python -m srcontrol.perturb_c_fit --config runs/g4/configs/c13.json \\
        --sample runs/perturb-c/control/<config_id>/data/s<seed> [--random-state <int>] \\
        [--equations <model_id>[:<variable>] ...] [--out <run dir under runs/>]

srcontrol.fit selects the stratum A models of data/models.json (srcontrol.fit.stratum_a_models).
The perturb-c model set is six retained stratum A models plus four stratum B replacement
models, so this wrapper replaces srcontrol.fit.stratum_a_models, for this process only, by a
function returning the data/models.json entries of the models whose <model_id>.npz is present in
the --sample directory, in data/models.json order, and then calls srcontrol.fit.main with the
arguments unchanged. Nothing else in srcontrol.fit is replaced: the c13 search, the warm-up, the
hall-of-fame record and run_meta.json (manifest_hash included) are srcontrol.fit's own.

Equation order within the fit is srcontrol.fit.select_equations over that model list: data/models.json
model order, then each model's equations[] order. For a sample directory holding exactly the ten
stratum A models this selects the same (model, variable) list as srcontrol.fit.

This module imports pysr only through srcontrol.fit.main and never imports roadrunner.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import srcontrol.fit as fit
from srcontrol.recovery import MODELS_PATH

SELECTION_RULE = ("the data/models.json entries whose <model_id>.npz is present in the --sample "
                  "directory, in data/models.json order (stratum ignored); equations in each "
                  "model's equations[] order (srcontrol.fit.select_equations)")


def models_in_sample(sample: Path) -> list[dict]:
    """data/models.json entries of the models whose npz is present in `sample`, in file order."""
    sample = Path(sample)
    models = json.loads(MODELS_PATH.read_text())["models"]
    known = {m["model_id"] for m in models}
    present = {p.stem for p in sample.glob("*.npz")}
    unknown = sorted(present - known)
    if unknown:
        raise SystemExit(f"{sample}: npz files for models absent from data/models.json: {unknown}")
    selected = [m for m in models if m["model_id"] in present]
    if not selected:
        raise SystemExit(f"{sample}: no model npz found")
    return selected


def selected_pairs(sample: Path, tokens: Sequence[str] | None = None) -> list[str]:
    """'<model_id>:<variable>' list this wrapper would fit, without fitting (no pysr import)."""
    return [f"{m['model_id']}:{v}"
            for m, v in fit.select_equations(models_in_sample(sample), tokens)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sample")
    known, _ = parser.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if known.sample is None:
        return fit.main(argv)                     # srcontrol.fit reports the missing argument
    sample = Path(known.sample)
    fit.stratum_a_models = lambda: models_in_sample(sample)
    return fit.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
