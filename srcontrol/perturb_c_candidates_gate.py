"""Derive deposited_rhs for pinned BioModels candidates and apply the integration gate.

    .venv/bin/python -m srcontrol.perturb_c_candidates_gate --seeds 80007 80008 80009 \\
        [--P 50 --N 10 --M 401]

Models: the seven SBML files pinned under runs/perturb-c/models/ by srcontrol.perturb_c_models_pin
(order of CANDIDATES below). Per model:
  - deposited_rhs in the dynamic species: srcontrol.perturb_c_biomodels_list.derive
    (imported unchanged), sympy.expand of the derived right-hand side; kinetic class by
    kinetic_class of that module; node_count, node_count_as_derived,
    node_count_monic as in srcontrol.perturb_c_biomodels_list; nominal initial values; SBML global parameters, compartment sizes
    and reaction-local parameters.
  - gate: states are the trajectory from the nominal initial values and
    N trajectories per seed from perturbed initial values (srcontrol.synth.generate_model: IC
    multiplier (1 + u), u ~ U(-P/100, P/100); M times numpy.linspace(0, horizon, M); failed draws
    replaced up to 10 x N; generate_model's protocol, run on one CandidateSimulator per model).
    Rates are roadrunner's at each state (srcontrol.synth.ModelSimulator; CandidateSimulator
    removes, in memory, an initial assignment on a dynamic species so its initial value can be set).
    Statistic per equation: max|deposited_rhs(X) - rate| / max|rate| over all states
    (srcontrol.synth.discrepancy). An equation passes iff <= 1e-8; a model passes iff every
    equation passes.
  - seeds: numpy.random.SeedSequence(seed).spawn(7); child i belongs to the i-th model of
    CANDIDATES; model i draws from numpy.random.default_rng(child i).
Writes runs/perturb-c/models/candidates_gate.json and candidates_gate.md. The per-model
'models_json_record' carries the fields of a data/models.json model entry; its sbml_path is
relative to data/ (as srcontrol.synth.ModelSimulator resolves it). Must not import pysr.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import libsbml
import numpy as np
import roadrunner
import sympy

from srcontrol.perturb_c_biomodels_list import derive, kinetic_class, monic_nodes, nodes
from srcontrol.perturb_c_models_pin import MODELS_DIR, verify as verify_models_manifest
from srcontrol.perturb_c_synth import source_hashes, verify_manifest
from srcontrol.recovery import parse
from srcontrol.synth import DRAW_CAP_FACTOR, ModelSimulator, _clean, discrepancy

ROOT = Path(__file__).resolve().parents[1]
GATE_THRESHOLD = 1e-8
SOURCES = ["srcontrol/perturb_c_candidates_gate.py", "srcontrol/perturb_c_models_pin.py",
           "srcontrol/perturb_c_biomodels_list.py", "srcontrol/perturb_c_synth.py",
           "srcontrol/synth.py", "srcontrol/recovery.py"]
CANDIDATE_LIST = ROOT / "runs/perturb-c/control/biomodels-candidates/candidates.json"
# model_id, horizon, basis (set_01 candidates_dynamic.csv values, as listed in candidates.json)
CANDIDATES = [
    ("BIOMD0000000004", 85.71, "oscillation"),
    ("BIOMD0000001047", 33.75, "settling"),
    ("BIOMD0000001012", 1000.0, "oscillation"),
    ("BIOMD0000000900", 67.92, "settling"),
    ("BIOMD0000000799", 93.33, "settling"),
    ("BIOMD0000000838", 154.2, "settling"),
    ("BIOMD0000000912", 750.0, "oscillation"),
]
USER_DECISIONS = {
    "date": "2026-09-24",
    "retrieval": {"question": "listed the 13 qualifying models of "
                              "runs/perturb-c/control/biomodels-candidates/candidates.md",
                  "answer": "Top 7 (Recommended)"},
    "horizons": {"question": "listed the set_01 horizon and basis of each of the seven models",
                 "answer": "Confirm as recorded (Recommended)"},
}


class CandidateSimulator(ModelSimulator):
    """srcontrol.synth.ModelSimulator, plus: an initial assignment whose symbol is a dynamic species
    is removed from the roadrunner instance (in memory; the pinned file is unchanged) after the
    nominal initial values (base) are read, so that a drawn initial value can be set. roadrunner
    refuses to set the initial value of a species that has an initial assignment."""

    def __init__(self, model: dict):
        super().__init__(model)
        ids = set(self.rr.getInitialAssignmentIds())
        self.removed_initial_assignments = [s for s in self.species if s in ids]
        for s in self.removed_initial_assignments:
            self.rr.removeInitialAssignment(s, True, True)
        if self.removed_initial_assignments:
            m = self.rr.model
            init = np.where(self.amount, m.getFloatingSpeciesInitAmounts()[self.index],
                            m.getFloatingSpeciesInitConcentrations()[self.index])
            if not np.allclose(init, self.base, rtol=1e-12, atol=0.0):
                raise SystemExit(f"{model['model_id']}: initial values changed after removing "
                                 f"initial assignments: {init} vs {self.base}")


def draw_trajectories(sim: CandidateSimulator, stop: float, P: float, N: int, M: int,
                      rng: np.random.Generator) -> tuple[dict, np.ndarray, np.ndarray]:
    """srcontrol.synth.generate_model's protocol on a given simulator: IC multiplier (1 + u),
    u ~ U(-P/100, P/100) per species per draw; times linspace(0, stop, M); a failed draw is
    replaced up to DRAW_CAP_FACTOR x N draws; roadrunner rates at every state."""
    S = len(sim.species)
    t = np.linspace(0.0, float(stop), M)
    cap = DRAW_CAP_FACTOR * N
    states, reasons, draws, failures = [], {}, 0, 0
    while len(states) < N and draws < cap:
        u = rng.uniform(-P / 100.0, P / 100.0, size=S)
        x0 = sim.base * (1.0 + u)
        draws += 1
        try:
            states.append(sim.simulate(x0, t))
        except RuntimeError as exc:
            failures += 1
            reason = (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]
            reasons[reason] = reasons.get(reason, 0) + 1
    R = len(states)
    X = np.array(states, dtype=float).reshape(R, M, S)
    D = np.empty_like(X)
    for r in range(R):
        for k in range(M):
            D[r, k] = sim.rates(t[k], X[r, k])
    return {"draws": draws, "failures": failures, "replicates": R, "draw_cap": cap,
            "failure_reasons": reasons}, X, D


def sbml_values(path: Path) -> dict:
    doc = libsbml.readSBMLFromFile(str(path))
    m = doc.getModel()
    return {
        "global_parameters": {p.getId(): (p.getValue() if p.isSetValue() else None)
                              for p in m.getListOfParameters()},
        "compartments": {c.getId(): (c.getSize() if c.isSetSize() else None)
                         for c in m.getListOfCompartments()},
        "local_parameters": {
            r.getId(): {lp.getId(): lp.getValue() for lp in
                        list(r.getKineticLaw().getListOfParameters())
                        + list(r.getKineticLaw().getListOfLocalParameters())}
            for r in m.getListOfReactions() if r.isSetKineticLaw()
            and (r.getKineticLaw().getNumParameters() or r.getKineticLaw().getNumLocalParameters())},
        "boundary_species": [s.getId() for s in m.getListOfSpecies() if s.getBoundaryCondition()],
        "time_units": m.getTimeUnits() or None,
        "n_initial_assignments": m.getNumInitialAssignments(),
        "n_assignment_rules": sum(1 for r in m.getListOfRules() if r.isAssignment()),
    }


def build_record(mid: str, horizon: float, basis: str, name: str | None, sha: str) -> tuple[dict, dict]:
    path = MODELS_DIR / f"{mid}.xml"
    d = derive(path)
    dyn = d["dynamic"]
    syms = {sympy.Symbol(s) for s in dyn}
    eqs = []
    for v in dyn:
        raw = parse(str(d["rhs"][v]), dyn)
        e = sympy.expand(raw)
        k, ds = kinetic_class(e, syms)
        eqs.append({"variable": v, "kinetic_class": k, "denominator_species": ds,
                    "deposited_rhs": str(e), "node_count": nodes(e),
                    "node_count_as_derived": nodes(raw), "node_count_monic": monic_nodes(str(e), dyn),
                    "distinct_variables": len(e.free_symbols & syms),
                    "weighted_size": None, "depth": None, "constant_count": None})
    vals = sbml_values(path)
    n_sat = sum(e["kinetic_class"] == "saturating" for e in eqs)
    record = {
        "model_id": mid, "stratum": "BioModels", "name": name, "domain": None,
        "kinetics_label": "saturating" if n_sat == len(eqs) else ("mass_action" if n_sat == 0 else "mixed"),
        "stop": float(horizon), "time_unit": vals["time_units"] or "time",
        "horizon_provenance": basis,
        "sha256": sha, "sbml_path": f"../runs/perturb-c/models/{mid}.xml",
        "n_equations": len(eqs), "dynamic_species": dyn,
        "boundary_species": vals["boundary_species"],
        "equations": eqs,
        "max_weighted_size": None, "max_expression_size": None, "complexity_budget": None,
    }
    extra = {"nominal_initial_values_sbml": d["initial"], "sbml_values": vals,
             "rate_rule_parameters": d["rate_rule_parameters"],
             "zero_rhs_species_removed": d["zero_rhs_removed"]}
    return record, extra


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_candidates_gate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--P", type=float, default=50.0)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--M", type=int, default=401)
    args = ap.parse_args(argv)

    manifest = verify_manifest()
    print(f"data verify_manifest exit {manifest['exit_code']} manifest_hash {manifest['manifest_hash']}")
    if manifest["exit_code"] != 0:
        raise SystemExit("data/verify_manifest.py failed:\n" + manifest["output"])
    mm = verify_models_manifest()
    print(f"models manifest exit {mm['exit_code']} manifest_hash {mm['manifest_hash']}")
    if mm["exit_code"] != 0:
        raise SystemExit(f"runs/perturb-c/models manifest failed: {mm['problems']}")
    prov = json.loads((MODELS_DIR / "PROVENANCE.json").read_text())["models"]
    candidate_list = {m["model_id"]: m for m in json.loads(CANDIDATE_LIST.read_text())["models"]}

    children = {s: np.random.SeedSequence(s).spawn(len(CANDIDATES)) for s in args.seeds}
    out_models = {}
    for i, (mid, horizon, basis) in enumerate(CANDIDATES):
        p = prov[mid]
        record, extra = build_record(mid, horizon, basis, p.get("name"), p["sha256"])
        cand_m = candidate_list.get(mid, {})
        cand_eq = {e["variable"]: e for e in cand_m.get("equations", [])}
        same_as_candidates = (cand_m.get("species") == record["dynamic_species"] and all(
            cand_eq.get(e["variable"], {}).get("deposited_rhs_derived") == e["deposited_rhs"]
            for e in record["equations"]))
        if cand_m.get("horizon") != horizon or cand_m.get("horizon_basis") != basis:
            raise SystemExit(f"{mid}: horizon differs from candidates.json")

        species = record["dynamic_species"]
        sim = CandidateSimulator(record)  # keeps its RoadRunner alive (roadrunner 2.10.0 segfault)
        t = np.linspace(0.0, horizon, args.M)
        Xn = sim.simulate(sim.base.copy(), t)
        Dn = np.array([sim.rates(t[k], Xn[k]) for k in range(args.M)])
        Xs, Ds = [Xn[None]], [Dn[None]]
        seed_recs = {}
        for s in args.seeds:
            child = children[s][i]
            rec, X, D = draw_trajectories(sim, horizon, args.P, args.N, args.M, np.random.default_rng(child))
            Xs.append(X)
            Ds.append(D)
            seed_recs[str(s)] = {"root": s, "entropy": child.entropy, "spawn_key": list(child.spawn_key),
                                 "bit_generator": "PCG64", "draws": rec["draws"], "failures": rec["failures"],
                                 "replicates": rec["replicates"], "failure_reasons": rec["failure_reasons"]}
        X = np.concatenate(Xs, axis=0)
        D = np.concatenate(Ds, axis=0)
        rows = discrepancy(record, species, X, D)
        rows_nominal = discrepancy(record, species, Xn[None], Dn[None])
        eqs = []
        for r, rn, e in zip(rows, rows_nominal, record["equations"]):
            v = r["max_rel"]
            ok = v is not None and bool(np.isfinite(v)) and v <= GATE_THRESHOLD
            eqs.append({"variable": e["variable"], "kinetic_class": e["kinetic_class"],
                        "denominator_species": e["denominator_species"],
                        "deposited_rhs": e["deposited_rhs"], "node_count": e["node_count"],
                        "node_count_as_derived": e["node_count_as_derived"],
                        "node_count_monic": e["node_count_monic"],
                        "gate_max_rel": v, "gate_max_abs": r["max_abs"], "max_abs_rate": r["max_abs_dxdt"],
                        "gate_max_rel_nominal_only": rn["max_rel"], "pass": bool(ok)})
        worst = max((e["gate_max_rel"] for e in eqs if e["gate_max_rel"] is not None), default=None)
        out_models[mid] = {
            "name": p.get("name"), "sha256": p["sha256"],
            "equal_to_set01_cache": p["equal_to_set01_cache"],
            "removed_initial_assignments": sim.removed_initial_assignments,
            "species": species, "species_units": ["amount" if a else "concentration" for a in sim.amount],
            "nominal_initial_values_roadrunner": sim.base.tolist(),
            "nominal_initial_values_sbml": extra["nominal_initial_values_sbml"],
            "n_equations": len(eqs), "n_saturating": sum(e["kinetic_class"] == "saturating" for e in eqs),
            "horizon": {"stop": horizon, "basis": basis, "source": "set_01 candidates_dynamic.csv "
                        "(candidates.json horizon, horizon_basis)",
                        "user_confirmation": {"date": USER_DECISIONS["date"],
                                              **USER_DECISIONS["horizons"]}},
            "derivation_equal_to_candidates_json": same_as_candidates,
            "equations": eqs,
            "gate": {"n_states": int(X.shape[0] * X.shape[1]), "trajectories": int(X.shape[0]),
                     "nominal_trajectory": True, "seeds": seed_recs, "worst_max_rel": worst,
                     "pass": all(e["pass"] for e in eqs)},
            "sbml_values": extra["sbml_values"],
            "rate_rule_parameters": extra["rate_rule_parameters"],
            "zero_rhs_species_removed": extra["zero_rhs_species_removed"],
            "models_json_record": record,
        }
        print(f"{mid}: {len(eqs)} eqs, {out_models[mid]['n_saturating']} saturating, worst {worst:.3g}, "
              f"pass {out_models[mid]['gate']['pass']}, states {out_models[mid]['gate']['n_states']}")
        del sim

    mm_after = verify_models_manifest()
    result = {
        "command": " ".join([".venv/bin/python -m srcontrol.perturb_c_candidates_gate"]
                            + list(sys.argv[1:] if argv is None else argv)),
        "gate": "deposited_rhs gate", "threshold": GATE_THRESHOLD,
        "statistic": "max|deposited_rhs(X) - roadrunner rate| / max|roadrunner rate| per equation over all "
                     "states (nominal trajectory plus N perturbed trajectories per seed; srcontrol.synth.discrepancy)",
        "pass_rule": "equation passes iff value <= threshold; model passes iff every equation passes",
        "P": args.P, "N": args.N, "M": args.M, "seeds": list(args.seeds),
        "seed_rule": "numpy.random.SeedSequence(seed).spawn(7); child i for the i-th model of 'order'",
        "order": [c[0] for c in CANDIDATES],
        "user_decisions": USER_DECISIONS,
        "data_manifest_hash": manifest["manifest_hash"], "data_verify_manifest_exit_code": manifest["exit_code"],
        "models_manifest_hash": mm_after["manifest_hash"], "models_manifest_verify_exit_code": mm_after["exit_code"],
        "roadrunner_version": roadrunner.__version__,
        "source_sha256": source_hashes(SOURCES),
        "models_json_record_note": "fields of a data/models.json model entry; sbml_path is relative to data/ "
                                   "(srcontrol.synth.ModelSimulator resolves DATA_DIR / sbml_path); "
                                   "weighted_size, depth, constant_count, max_weighted_size, max_expression_size "
                                   "and complexity_budget are null: the repository holds no code or written "
                                   "definition that computes them. stratum is 'BioModels'.",
        "pass": [m for m, r in out_models.items() if r["gate"]["pass"]],
        "fail": [m for m, r in out_models.items() if not r["gate"]["pass"]],
        "models": out_models,
    }
    (MODELS_DIR / "candidates_gate.json").write_text(json.dumps(_clean(result), indent=2) + "\n")
    lines = ["# BioModels candidates: pinning and deposited_rhs gate", "",
             f"P = {args.P:g}, N = {args.N}, M = {args.M}, seeds {list(args.seeds)} plus the nominal trajectory; "
             f"threshold {GATE_THRESHOLD:g}. data manifest_hash {manifest['manifest_hash']}; models manifest_hash "
             f"{mm_after['manifest_hash']}.", "",
             "| model | sha256 = set_01 cache | species | equations | saturating | horizon (basis) | worst max_rel | "
             "draws/failures per seed | pass |", "|---|---|---|---|---|---|---|---|---|"]
    for mid, r in out_models.items():
        df = ", ".join(f"{v['draws']}/{v['failures']}" for v in r["gate"]["seeds"].values())
        lines.append(f"| {mid} | {'yes' if r['equal_to_set01_cache'] else 'no'} | {', '.join(r['species'])} | "
                     f"{r['n_equations']} | {r['n_saturating']} | {r['horizon']['stop']:g} ({r['horizon']['basis']}) | "
                     f"{r['gate']['worst_max_rel']:.3g} | {df} | {'yes' if r['gate']['pass'] else 'no'} |")
    lines += ["", "## Equations", "", "| model | variable | class | node_count | max_rel | deposited_rhs |",
              "|---|---|---|---|---|---|"]
    for mid, r in out_models.items():
        for e in r["equations"]:
            lines.append(f"| {mid} | {e['variable']} | {e['kinetic_class']} | {e['node_count']} | "
                         f"{e['gate_max_rel']:.3g} | `{e['deposited_rhs']}` |")
    lines += ["", f"Pass: {', '.join(result['pass']) or 'none'}. Fail: {', '.join(result['fail']) or 'none'}.",
              f"Command: `{result['command']}`"]
    (MODELS_DIR / "candidates_gate.md").write_text("\n".join(lines) + "\n")
    print(f"pass {result['pass']} fail {result['fail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
