"""Noise-free synthetic data for the 10 stratum A models under the fixed protocol.

    .venv/bin/python -m srcontrol.synth --P <percent> --N <replicates> --M <times> \\
        --seed <int> --out <dir under runs/>

Protocol:
- Initial conditions: the SBML's own initial values. Each dynamic species value is multiplied by
  (1 + u), u ~ Uniform(-P/100, +P/100), drawn independently per species per draw. A zero initial
  value stays zero. P < 100.
- Times: M uniformly spaced times on [0, stop], endpoints included (numpy.linspace).
- Targets: at every sampled state, dx/dt of each dynamic species evaluated by roadrunner with
  the state set explicitly (no numerical differentiation).
- Units: each state and target is in the units of the species symbol as it appears in SBML math,
  which is the unit of deposited_rhs: concentration for hasOnlySubstanceUnits=false, amount for
  hasOnlySubstanceUnits=true. Amount rates from roadrunner are divided by the compartment volume
  for concentration species; every compartment involved must be constant (checked).
- Integration failures: a failed draw is replaced by a further draw until N replicates succeed,
  capped at 10 x N draws per model. Integrator settings are roadrunner defaults for every model.
- Seeds: numpy.random.SeedSequence(seed).spawn(10), one child per stratum A model in
  data/models.json order; model i draws from numpy.random.default_rng(child i).

Output: <out>/<model_id>.npz (t (M,), X (R, M, S), dXdt (R, M, S), species (S,)) and
<out>/meta.json. This module must not import pysr (JIT conflict with roadrunner).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import libsbml
import numpy as np
import roadrunner
import sympy

from srcontrol.recovery import MODELS_PATH, REPO_ROOT, _manifest_hash, parse, symbol_table

DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
DRAW_CAP_FACTOR = 10
DISCREPANCY_THRESHOLD = 1e-6


def stratum_a_models() -> list[dict]:
    models = json.loads(MODELS_PATH.read_text())["models"]
    return [m for m in models if m["stratum"] == "A"]


class ModelSimulator:
    """One roadrunner instance for one model, with state and rate access in deposited_rhs units."""

    def __init__(self, model: dict):
        self.model = model
        self.species = list(model["dynamic_species"])
        path = DATA_DIR / model["sbml_path"]
        self._check_constant_compartments(path)
        self.rr = roadrunner.RoadRunner(str(path))
        ids = list(self.rr.model.getFloatingSpeciesIds())
        missing = [s for s in self.species if s not in ids]
        if missing:
            raise SystemExit(f"{model['model_id']}: dynamic species not floating in roadrunner: "
                             f"{missing}")
        self.index = np.array([ids.index(s) for s in self.species], dtype=np.int32)
        self.amount = np.array([bool(self.rr.getHasOnlySubstanceUnits(s)) for s in self.species])
        volumes = self.rr.model.getCompartmentVolumes()
        self.volume = np.array([
            volumes[self.rr.model.getCompartmentIndexForFloatingSpecies(int(i))]
            for i in self.index
        ])
        init_conc = self.rr.model.getFloatingSpeciesInitConcentrations()[self.index]
        init_amt = self.rr.model.getFloatingSpeciesInitAmounts()[self.index]
        self.base = np.where(self.amount, init_amt, init_conc).astype(float)
        self.selections = ["time"] + [s if a else f"[{s}]" for s, a in
                                      zip(self.species, self.amount)]
        self.rate_names = [f"{s}'" for s in self.species]

    def _check_constant_compartments(self, path: Path) -> None:
        doc = libsbml.readSBMLFromFile(str(path))
        sbml = doc.getModel()
        ruled = {r.getVariable() for r in sbml.getListOfRules()}
        for s in self.species:
            comp = sbml.getCompartment(sbml.getSpecies(s).getCompartment())
            if not comp.getConstant() or comp.getId() in ruled:
                raise SystemExit(f"{self.model['model_id']}: compartment {comp.getId()} of {s} "
                                 f"is not constant; concentration rates need a volume term")

    def _set(self, setter_amount, setter_conc, values: np.ndarray) -> None:
        if self.amount.any():
            setter_amount(self.index[self.amount], values[self.amount])
        if (~self.amount).any():
            setter_conc(self.index[~self.amount], values[~self.amount])

    def simulate(self, x0: np.ndarray, t: np.ndarray) -> np.ndarray:
        """States (M, S) from initial values x0; raises RuntimeError on integration failure."""
        m = self.rr.model
        self._set(m.setFloatingSpeciesInitAmounts, m.setFloatingSpeciesInitConcentrations, x0)
        self.rr.reset()
        result = np.asarray(self.rr.simulate(times=list(t), selections=self.selections))
        if result.shape != (len(t), 1 + len(self.species)):
            raise RuntimeError(f"unexpected result shape {result.shape}")
        if not np.array_equal(result[:, 0], t):
            raise RuntimeError("output times differ from requested times")
        states = result[:, 1:]
        if not np.all(np.isfinite(states)):
            raise RuntimeError("non-finite state in trajectory")
        if not np.allclose(states[0], x0, rtol=1e-12, atol=0.0):
            raise RuntimeError(f"initial state {states[0]} differs from draw {x0}")
        return states

    def rates(self, t: float, x: np.ndarray) -> np.ndarray:
        """dx/dt (S,) at state x and time t, in the units of the species symbols."""
        m = self.rr.model
        m.setTime(float(t))
        self._set(m.setFloatingSpeciesAmounts, m.setFloatingSpeciesConcentrations, x)
        named = self.rr.getRatesOfChangeNamedArray()
        cols = list(named.colnames)
        amount_rate = np.array([named[0, cols.index(n)] for n in self.rate_names])
        return np.where(self.amount, amount_rate, amount_rate / self.volume)


def generate_model(model: dict, P: float, N: int, M: int,
                   rng: np.random.Generator) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    sim = ModelSimulator(model)
    S = len(sim.species)
    t = np.linspace(0.0, float(model["stop"]), M)
    cap = DRAW_CAP_FACTOR * N
    states, kept, failed, reasons = [], [], [], {}
    draws = 0
    while len(states) < N and draws < cap:
        u = rng.uniform(-P / 100.0, P / 100.0, size=S)
        x0 = sim.base * (1.0 + u)
        draw_index = draws
        draws += 1
        try:
            states.append(sim.simulate(x0, t))
            kept.append(draw_index)
        except RuntimeError as exc:
            failed.append(draw_index)
            reason = (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]
            reasons[reason] = reasons.get(reason, 0) + 1

    R = len(states)
    X = np.array(states, dtype=float).reshape(R, M, S)
    dXdt = np.empty_like(X)
    for r in range(R):
        for k in range(M):
            dXdt[r, k] = sim.rates(t[k], X[r, k])

    record = {
        "stop": float(model["stop"]),
        "species": sim.species,
        "species_units": ["amount" if a else "concentration" for a in sim.amount],
        "sbml_initial_values": sim.base.tolist(),
        "draws": draws,
        "failures": len(failed),
        "replicates": R,
        "shortfall": N - R,
        "draw_cap": cap,
        "kept_draw_indices": kept,
        "failed_draw_indices": failed,
        "failure_reasons": reasons,
    }
    return record, t, X, dXdt


def discrepancy(model: dict, species: list[str], X: np.ndarray, dXdt: np.ndarray) -> list[dict]:
    """Per equation: deposited_rhs (sympy, lambdified with numpy) against roadrunner dx/dt."""
    table = symbol_table(species)
    symbols = [table[s] for s in species]
    flat_x = X.reshape(-1, len(species))
    rows = []
    for eq in model["equations"]:
        j = species.index(eq["variable"])
        expr = parse(eq["deposited_rhs"], species)
        unknown = expr.free_symbols - set(symbols)
        if unknown:
            raise SystemExit(f"{model['model_id']} {eq['variable']}: deposited_rhs has symbols "
                             f"outside dynamic_species: {sorted(map(str, unknown))}")
        f = sympy.lambdify(symbols, expr, modules="numpy")
        target = dXdt[..., j].reshape(-1)
        if target.size == 0:
            rows.append({"variable": eq["variable"], "kinetic_class": eq["kinetic_class"],
                         "max_abs": None, "max_rel": None, "max_abs_dxdt": None})
            continue
        with np.errstate(all="ignore"):
            value = np.broadcast_to(np.asarray(f(*flat_x.T), dtype=float), target.shape)
        diff = np.abs(value - target)
        max_abs = float(np.max(diff)) if np.all(np.isfinite(diff)) else float("nan")
        scale = float(np.max(np.abs(target)))
        if np.isnan(max_abs):
            max_rel = float("nan")
        elif scale > 0:
            max_rel = max_abs / scale
        else:
            max_rel = 0.0 if max_abs == 0 else float("inf")
        rows.append({"variable": eq["variable"], "kinetic_class": eq["kinetic_class"],
                     "max_abs": max_abs, "max_rel": max_rel, "max_abs_dxdt": scale})
    return rows


def _json_number(value):
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return _json_number(obj)


def _resolve_out(out: str) -> Path:
    path = (Path.cwd() / out).resolve() if not Path(out).is_absolute() else Path(out).resolve()
    runs = RUNS_DIR.resolve()
    if runs != path and runs not in path.parents:
        raise SystemExit(f"--out must be under {runs}; got {path}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.synth", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--P", type=float, required=True, help="percent perturbation, 0 <= P < 100")
    parser.add_argument("--N", type=int, required=True, help="replicates per model")
    parser.add_argument("--M", type=int, required=True, help="measurement times on [0, stop]")
    parser.add_argument("--seed", type=int, required=True, help="root seed")
    parser.add_argument("--out", required=True, help="output directory under runs/")
    args = parser.parse_args(argv)
    if not 0 <= args.P < 100:
        parser.error("P must satisfy 0 <= P < 100")
    if args.N < 1 or args.M < 2:
        parser.error("N >= 1 and M >= 2 are required")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    out = _resolve_out(args.out)

    manifest_hash = _manifest_hash()
    print(f"manifest_hash {manifest_hash}")
    models = stratum_a_models()
    if len(models) != 10:
        raise SystemExit(f"expected 10 stratum A models, found {len(models)}")

    root = np.random.SeedSequence(args.seed)
    children = root.spawn(len(models))
    out.mkdir(parents=True, exist_ok=True)

    # Keep the RoadRunner referenced while its integrator is read (a temporary crashes).
    probe = roadrunner.RoadRunner(str(DATA_DIR / models[0]["sbml_path"]))
    integrator = probe.getIntegrator()
    integrator_record = {
        "name": integrator.getName(),
        "settings": {k: integrator.getValue(k) for k in integrator.getSettings()},
        "changed_from_default": False,
    }
    del integrator, probe

    per_model = {}
    all_rows = []
    for model, child in zip(models, children):
        mid = model["model_id"]
        rng = np.random.default_rng(child)
        record, t, X, dXdt = generate_model(model, args.P, args.N, args.M, rng)
        rows = discrepancy(model, record["species"], X, dXdt)
        record["seed"] = {"entropy": child.entropy, "spawn_key": list(child.spawn_key),
                          "bit_generator": "PCG64"}
        record["discrepancy"] = rows
        per_model[mid] = record
        all_rows.extend({"model_id": mid, **row} for row in rows)
        np.savez(out / f"{mid}.npz", t=t, X=X, dXdt=dXdt,
                 species=np.array(record["species"], dtype=np.str_))
        worst = max((r["max_rel"] for r in rows if r["max_rel"] is not None), default=None)
        print(f"{mid}: draws {record['draws']} failures {record['failures']} "
              f"replicates {record['replicates']} max_rel_discrepancy {worst}")

    scored = [r for r in all_rows if r["max_rel"] is not None]
    worst = max(scored, key=lambda r: (np.nan_to_num(r["max_rel"], nan=np.inf))) if scored else None
    over = [f"{r['model_id']}:{r['variable']}" for r in scored
            if not (r["max_rel"] <= DISCREPANCY_THRESHOLD)]

    meta = {
        "command": " ".join([".venv/bin/python -m srcontrol.synth"] + list(
            sys.argv[1:] if argv is None else argv)),
        "P": args.P,
        "N": args.N,
        "M": args.M,
        "seed": args.seed,
        "manifest_hash": manifest_hash,
        "roadrunner_version": roadrunner.__version__,
        "integrator": integrator_record,
        "seed_derivation": ("numpy.random.SeedSequence(seed).spawn(10); child i belongs to the "
                            "i-th stratum A model in data/models.json order; each draw takes "
                            "rng.uniform(-P/100, P/100, size=S) from default_rng(child i), "
                            "draw indices in kept_draw_indices/failed_draw_indices count from 0"),
        "protocol": {
            "initial_conditions": "SBML initial value * (1 + u), u ~ Uniform(-P/100, P/100) per "
                                  "species per draw; zero stays zero",
            "times": "numpy.linspace(0, stop, M)",
            "targets": "roadrunner getRatesOfChangeNamedArray at each sampled state set explicitly "
                       "(time and species values); amount rate divided by the constant "
                       "compartment volume for concentration species",
            "draw_cap": f"{DRAW_CAP_FACTOR} x N draws per model",
        },
        "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)"},
        "discrepancy_threshold": DISCREPANCY_THRESHOLD,
        "n_equations": len(all_rows),
        "max_relative_discrepancy": None if worst is None else {
            "value": worst["max_rel"], "model_id": worst["model_id"],
            "variable": worst["variable"]},
        "equations_over_threshold": over,
        "models": per_model,
    }
    (out / "meta.json").write_text(json.dumps(_clean(meta), indent=2) + "\n")
    if worst is not None:
        print(f"max relative discrepancy {worst['max_rel']} ({worst['model_id']} "
              f"{worst['variable']}) over {len(all_rows)} equations")
    print(f"equations over {DISCREPANCY_THRESHOLD}: {over or 'none'}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
