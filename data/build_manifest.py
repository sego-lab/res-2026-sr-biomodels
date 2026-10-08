"""Regenerate data/MANIFEST.json.

Records, for every file under data/ that is part of the pinned source set, its sha256, its byte
count, and its dimensions. Dimensions are counts read from the file itself: for an SBML file the
number of species, parameters, reactions, and rules; for models.json the number of models and
equations. Run from anywhere; paths resolve against this file's directory.

    .venv/bin/python data/build_manifest.py

Nothing under data/ is edited by hand. This script is the only writer of MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = DATA_DIR / "MANIFEST.json"
SBML_NS = "{http://www.sbml.org/sbml/level2/version4}"


def sha256_of(path: Path) -> str:
    """Return the hex sha256 of one file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tag(element: ElementTree.Element) -> str:
    """Return an element's tag with its namespace stripped."""
    return element.tag.rsplit("}", 1)[-1]


def sbml_dimensions(path: Path) -> dict[str, int]:
    """Count the SBML constructs whose presence changes what a trajectory means.

    Namespace-independent: elements are matched on their local name, so an SBML level or
    version other than the one these files carry is counted the same way.
    """
    root = ElementTree.parse(path).getroot()
    counts = {
        "species": 0,
        "boundary_species": 0,
        "parameters": 0,
        "reactions": 0,
        "assignment_rules": 0,
        "rate_rules": 0,
        "algebraic_rules": 0,
        "events": 0,
        "initial_assignments": 0,
        "compartments": 0,
        "function_definitions": 0,
    }
    for element in root.iter():
        name = _tag(element)
        if name == "species":
            counts["species"] += 1
            if element.get("boundaryCondition") == "true":
                counts["boundary_species"] += 1
        elif name == "parameter":
            counts["parameters"] += 1
        elif name == "reaction":
            counts["reactions"] += 1
        elif name == "assignmentRule":
            counts["assignment_rules"] += 1
        elif name == "rateRule":
            counts["rate_rules"] += 1
        elif name == "algebraicRule":
            counts["algebraic_rules"] += 1
        elif name == "event":
            counts["events"] += 1
        elif name == "initialAssignment":
            counts["initial_assignments"] += 1
        elif name == "compartment":
            counts["compartments"] += 1
        elif name == "functionDefinition":
            counts["function_definitions"] += 1
    return counts


def models_json_dimensions(path: Path) -> dict[str, int]:
    """Count what models.json carries: models and equations, by stratum."""
    payload = json.loads(path.read_text())
    models = payload["models"]
    counts = {
        "models": len(models),
        "equations": sum(model["n_equations"] for model in models),
    }
    for stratum in sorted({model["stratum"] for model in models}):
        subset = [model for model in models if model["stratum"] == stratum]
        counts[f"models_stratum_{stratum}"] = len(subset)
        counts[f"equations_stratum_{stratum}"] = sum(model["n_equations"] for model in subset)
    return counts


def provenance_json_dimensions(path: Path) -> dict[str, int]:
    """Count the retrieval records in models/PROVENANCE.json."""
    payload = json.loads(path.read_text())
    return {"records": len(payload["models"])}


def build() -> dict[str, object]:
    """Return the manifest payload for every pinned file under data/."""
    files: dict[str, dict[str, object]] = {}
    provenance = json.loads((DATA_DIR / "models" / "PROVENANCE.json").read_text())["models"]

    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(DATA_DIR).as_posix()
        parts = path.relative_to(DATA_DIR).parts
        # This directory holds its own scripts and its own README; neither is source data, and
        # neither is __pycache__.
        if relative.endswith(".py") or relative in {"MANIFEST.json", "README.md"}:
            continue
        if any(part.startswith((".", "__")) for part in parts):
            continue
        entry: dict[str, object] = {
            "sha256": sha256_of(path),
            "bytes": path.stat().st_size,
        }
        if path.suffix == ".xml":
            entry["dimensions"] = sbml_dimensions(path)
            record = provenance.get(path.stem)
            if record is not None:
                entry["source_url"] = record["url"]
                entry["retrieved"] = record["retrieved"]
                entry["provenance_sha256_matches"] = record["sha256"] == entry["sha256"]
        elif relative == "models.json":
            entry["dimensions"] = models_json_dimensions(path)
        elif relative == "models/PROVENANCE.json":
            entry["dimensions"] = provenance_json_dimensions(path)
        files[relative] = entry

    digest = hashlib.sha256(
        json.dumps({name: entry["sha256"] for name, entry in files.items()}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "note": (
            "sha256, byte count and dimensions of every pinned file under data/. "
            "manifest_hash is the sha256 of the {path: sha256} map and is the data version "
            "recorded in an investigation's plan.json."
        ),
        "manifest_hash": digest,
        "n_files": len(files),
        "files": files,
    }


def main() -> None:
    payload = build()
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    print(f"wrote {MANIFEST_PATH} with {payload['n_files']} files")
    print(f"manifest_hash {payload['manifest_hash']}")


if __name__ == "__main__":
    main()
