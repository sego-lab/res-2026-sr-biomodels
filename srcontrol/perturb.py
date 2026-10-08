"""Level samples for the six perturb-a axes, derived from the control-a samples.

    .venv/bin/python -m srcontrol.perturb --axis {n,p,m,noise,deriv,window} --level <value> \\
        --seed <root seed>
    .venv/bin/python -m srcontrol.perturb --axis <axis> --check-control

Control protocol (control-a, srcontrol.synth): (P, N, M) = (50, 10, 51), noise-free states, exact
roadrunner dx/dt targets, t = numpy.linspace(0, stop, 51) with stop from data/models.json. Root seed
s gives numpy.random.SeedSequence(s).spawn(10); child i drives the i-th stratum A model in
data/models.json order, and draw d takes u = rng.uniform(-P/100, P/100, size=S), x0 = base * (1 + u).
Control samples: runs/g4/data/p50-n10-m51-s<seed> (their meta.json holds kept_draw_indices and
failed_draw_indices per model).

Each level changes one axis. --level takes the number in the level name.
- n (--level N, 1 <= N <= 10): X[:N], dXdt[:N] and t of the control sample. draws =
  kept_draw_indices[N-1] + 1, failures = failed draw indices below that. Level N<N>; severity
  10 - N; midpoint ceil((10 - N)/2); range limit N = 1.
- p (--level d, d >= 1): P = 50/d, srcontrol.synth.generate_model with N = 10, M = 51 and rng from
  child i (same draw stream and replacement rule as synth, cap 10 x N draws). Level d<d>; severity
  d; midpoint d/2; range limit d = 500.
- m (--level M, 2 <= M <= 51): t = linspace(0, stop, M); control kept draws simulated on t (x0
  rebuilt by replaying the draw stream); dXdt from roadrunner rates. Level M<M>; severity
  50/(M-1); midpoint severity/2 (M_mid - 1 = 2(M - 1)); range limit M = 2.
- noise (--level sigma, sigma >= 0): X = X_control * (1 + sigma * e), e =
  default_rng(SeedSequence(entropy=seed, spawn_key=(10, i))).standard_normal(X.shape) for stratum A
  model i (the same e at every sigma); dXdt and t unchanged. Level sigma<sigma>; severity sigma;
  midpoint sigma/2; range limit sigma = 0.5.
- deriv (--level hdt, decimal or p/q): h = hdt * dt, dt = stop/50, hdt = p/q in lowest terms.
  Control kept draws (x0 as for m) are simulated on linspace(0, stop, 50q + 1); control time index
  k is fine index kq and stencil states sit at fine offsets of p. Target at control time t:
  (x(t+h) - x(t-h))/(2h); where t - h < 0, (-3x(t) + 4x(t+h) - x(t+2h))/(2h); where t + h > stop,
  (3x(t) - 4x(t-h) + x(t-2h))/(2h). X = control X, t = control t. Level h<hdt>; severity hdt;
  midpoint hdt/2; range limit hdt = 5.
- window (--level d, d >= 1): t = linspace(0, stop/d, 51); control kept draws simulated (x0 as for
  m); dXdt from rates. Level d<d>; severity d; midpoint d/2; range limit d = 1000.

Replacement (m, deriv, window): a control kept draw that fails to integrate at the level is replaced
by further draws of the same stream after the control's last draw index, until 10 replicates
succeed or 100 draws (control draws included) have been made. draws and failures count the control
draws and failures plus the level-specific ones. In deriv a replacement replicate takes its X from
the fine-grid states at the control times (no control X exists for it).

--check-control runs the generator at the control value for seeds 80007-80009 (n:
N = 10, plus N = 1..9 in memory; p: d = 1; m: M = 51; noise: sigma = 0; window: d = 1; deriv:
hdt = 1, 0.1, 0.01) and writes runs/perturb/control-check/<axis>.json and runs/perturb/control-check/summary.txt. Check
samples go to runs/perturb/control-check/<axis>/<level>/data/s<seed>/.

Output: runs/perturb/<axis>/<level>/data/s<seed>/<model_id>.npz (t (M,), X (R, M, S),
dXdt (R, M, S), species (S,)), meta.json there, and runs/perturb/<axis>/<level>/level.json.
meta.json models[<id>].stop is the data/models.json horizon; t_end is the last sampled time.

The generators never read deposited_rhs: each model's equations[] entry is dropped on load. This
module must not import pysr (JIT conflict with roadrunner).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np
import roadrunner

from srcontrol.recovery import REPO_ROOT, _manifest_hash
from srcontrol.synth import (DATA_DIR, DRAW_CAP_FACTOR, RUNS_DIR, ModelSimulator, _clean,
                             generate_model, stratum_a_models)

AXES = ("n", "p", "m", "noise", "deriv", "window")
P0, N0, M0 = 50.0, 10, 51
CONTROL_SEEDS = (80007, 80008, 80009)
PERTURB_DIR = RUNS_DIR / "perturb"
CHECK_DIR = PERTURB_DIR / "control-check"
CHECK_THRESHOLD = 1e-12
NOISE_SPAWN_BRANCH = 10
CONTROL_VALUE = {"n": "10", "p": "1", "m": "51", "noise": "0", "window": "1"}
DERIV_CHECK_VALUES = ("1", "0.1", "0.01")
# Deriv control-check rule: a step h -> h/10 is second order when the
# relative RMS error falls by a factor in [50, 200]; a smaller factor is attributed to the
# integration floor when the error at h/10 is at most 10 x (RMS(rtol |x| + atol) / (h/10)) /
# RMS(dx/dt); any other step fails the check. A factor above 200 is reported and does not fail it.
DERIV_RATIO_BAND = (50.0, 200.0)
DERIV_FLOOR_FACTOR = 10.0
GENERATOR_PATH = Path(__file__).resolve()
SYNTH_PATH = GENERATOR_PATH.parent / "synth.py"


def rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(value: float) -> str:
    return "%.12g" % float(value)


def _num(value: float):
    value = float(value)
    return int(value) if value.is_integer() else value


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, default=_json_default) + "\n")


def models_without_equations() -> list[dict]:
    """Stratum A models in data/models.json order with equations[] (deposited_rhs) dropped."""
    models = [{k: v for k, v in m.items() if k != "equations"} for m in stratum_a_models()]
    if len(models) != 10:
        raise SystemExit(f"expected 10 stratum A models, found {len(models)}")
    return models


def parse_level(axis: str, text: str) -> dict:
    """Level parameters, name, severity, midpoint severity and range-limit flag."""
    lv = {"axis": axis, "text": text, "P": P0, "N": N0, "M": M0}
    if axis == "n":
        N = int(text)
        if str(N) != text.strip() or not 1 <= N <= N0:
            raise ValueError(f"n level must be an integer 1..{N0}; got {text}")
        dN = N0 - N
        lv.update(level_name=f"N{N}", value={"N": N, "dN": dN}, severity=dN,
                  midpoint_severity=math.ceil(dN / 2), range_limit=N == 1, N=N,
                  is_control=N == N0)
    elif axis == "p":
        d = float(text)
        if not d >= 1:
            raise ValueError(f"p level d must be >= 1; got {text}")
        lv.update(level_name=f"d{fmt(d)}", value={"d": _num(d), "P": P0 / d}, severity=_num(d),
                  midpoint_severity=d / 2, range_limit=d == 500, P=P0 / d, is_control=d == 1)
    elif axis == "m":
        M = int(text)
        if str(M) != text.strip() or not 2 <= M <= M0:
            raise ValueError(f"m level must be an integer 2..{M0}; got {text}")
        k = M - 1
        sev = (M0 - 1) / k
        lv.update(level_name=f"M{M}", value={"M": M, "k": k}, severity=sev,
                  midpoint_severity=sev / 2, range_limit=M == 2, M=M, is_control=M == M0)
    elif axis == "noise":
        sigma = float(text)
        if not sigma >= 0:
            raise ValueError(f"noise level sigma must be >= 0; got {text}")
        lv.update(level_name=f"sigma{fmt(sigma)}", value={"sigma": _num(sigma)},
                  severity=_num(sigma), midpoint_severity=sigma / 2, range_limit=sigma == 0.5,
                  sigma=sigma, is_control=sigma == 0)
    elif axis == "deriv":
        frac = Fraction(text.strip())
        if frac <= 0:
            raise ValueError(f"deriv level hdt must be > 0; got {text}")
        hdt = float(frac)
        lv.update(level_name=f"h{fmt(hdt)}",
                  value={"hdt": str(frac), "hdt_float": hdt, "p": frac.numerator,
                         "q": frac.denominator},
                  severity=_num(hdt), midpoint_severity=hdt / 2, range_limit=frac == 5,
                  frac=frac, is_control=False)
    elif axis == "window":
        d = float(text)
        if not d >= 1:
            raise ValueError(f"window level d must be >= 1; got {text}")
        lv.update(level_name=f"d{fmt(d)}", value={"d": _num(d), "t_end_fraction": 1.0 / d},
                  severity=_num(d), midpoint_severity=d / 2, range_limit=d == 1000, d=d,
                  is_control=d == 1)
    else:
        raise ValueError(f"unknown axis {axis}")
    return lv


def control_dir(seed: int) -> Path:
    return RUNS_DIR / "g4" / "data" / f"p50-n10-m51-s{seed}"


def load_control(seed: int, models: list[dict], manifest_hash: str):
    cdir = control_dir(seed)
    meta = json.loads((cdir / "meta.json").read_text())
    expect = {"seed": seed, "P": P0, "N": N0, "M": M0, "manifest_hash": manifest_hash}
    for key, value in expect.items():
        if meta.get(key) != value:
            raise SystemExit(f"{rel(cdir)}/meta.json {key} = {meta.get(key)!r}, expected {value!r}")
    arrays = {}
    for model in models:
        mid = model["model_id"]
        with np.load(cdir / f"{mid}.npz") as z:
            a = {"t": np.array(z["t"]), "X": np.array(z["X"]), "dXdt": np.array(z["dXdt"]),
                 "species": [str(s) for s in z["species"]]}
        if a["species"] != list(model["dynamic_species"]):
            raise SystemExit(f"{mid}: control species {a['species']} differ from dynamic_species")
        rec = meta["models"][mid]
        if a["X"].shape[0] != rec["replicates"] or len(rec["kept_draw_indices"]) != rec["replicates"]:
            raise SystemExit(f"{mid}: control replicate count inconsistent with meta.json")
        arrays[mid] = a
    return cdir, meta, arrays


def seed_children(seed: int, count: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(seed).spawn(count)


def seed_record(child: np.random.SeedSequence) -> dict:
    return {"entropy": child.entropy, "spawn_key": list(child.spawn_key), "bit_generator": "PCG64"}


def _reason(exc: Exception) -> str:
    return (str(exc).strip().splitlines() or ["(empty message)"])[0][:300]


def replay_x0(sim: ModelSimulator, child, ctrl_rec: dict, ctrl_X: np.ndarray):
    """Replay the control draw stream; x0 of each control kept draw, and the rng after the last
    control draw."""
    rng = np.random.default_rng(child)
    S = len(sim.species)
    kept = list(ctrl_rec["kept_draw_indices"])
    by_index = {}
    for d in range(ctrl_rec["draws"]):
        u = rng.uniform(-P0 / 100.0, P0 / 100.0, size=S)
        if d in kept:
            by_index[d] = sim.base * (1.0 + u)
    x0s = [by_index[d] for d in kept]
    for r, x0 in enumerate(x0s):
        if not np.allclose(ctrl_X[r, 0], x0, rtol=1e-12, atol=0.0):
            raise SystemExit(f"{sim.model['model_id']}: replayed x0 of draw {kept[r]} differs from "
                             f"control X[{r}, 0]")
    return rng, kept, x0s


def simulate_level(sim: ModelSimulator, child, ctrl_rec: dict, ctrl_X: np.ndarray,
                   t_sim: np.ndarray, N: int = N0):
    """Simulate control kept draws on t_sim with replacement; returns record, states, and per
    replicate the control row it came from (None for a replacement draw)."""
    rng, kept_ctrl, x0s = replay_x0(sim, child, ctrl_rec, ctrl_X)
    S = len(sim.species)
    cap = DRAW_CAP_FACTOR * N
    kept, states, rows, level_failed, reasons = [], [], [], [], {}

    def attempt(d, x0, row):
        try:
            states.append(sim.simulate(x0, t_sim))
            kept.append(d)
            rows.append(row)
        except RuntimeError as exc:
            level_failed.append(d)
            reason = _reason(exc)
            reasons[reason] = reasons.get(reason, 0) + 1

    for row, (d, x0) in enumerate(zip(kept_ctrl, x0s)):
        attempt(d, x0, row)
    draws = int(ctrl_rec["draws"])
    while len(states) < N and draws < cap:
        u = rng.uniform(-P0 / 100.0, P0 / 100.0, size=S)
        d = draws
        draws += 1
        attempt(d, sim.base * (1.0 + u), None)
    ctrl_failed = list(ctrl_rec["failed_draw_indices"])
    record = {
        "draws": draws,
        "failures": len(ctrl_failed) + len(level_failed),
        "replicates": len(states),
        "shortfall": N - len(states),
        "draw_cap": cap,
        "kept_draw_indices": kept,
        "failed_draw_indices": sorted(ctrl_failed + level_failed),
        "control_draws": int(ctrl_rec["draws"]),
        "control_failed_draw_indices": ctrl_failed,
        "level_failed_draw_indices": level_failed,
        "replacement_draw_indices": [d for d, r in zip(kept, rows) if r is None],
        "failure_reasons": reasons,
        "control_failure_reasons": ctrl_rec.get("failure_reasons", {}),
    }
    return record, states, rows


def base_record(model: dict, ctrl_rec: dict) -> dict:
    return {"stop": float(model["stop"]), "species": list(ctrl_rec["species"]),
            "species_units": ctrl_rec.get("species_units"),
            "sbml_initial_values": ctrl_rec.get("sbml_initial_values")}


def fd_targets(fine: np.ndarray, p: int, q: int, h: float, n_times: int = M0):
    """Finite-difference targets (n_times, S) at fine indices kq from fine-grid states."""
    n_int = (n_times - 1) * q
    if fine.shape[0] != n_int + 1:
        raise ValueError(f"fine grid has {fine.shape[0]} rows, expected {n_int + 1}")
    out = np.empty((n_times, fine.shape[1]))
    kinds = []
    for k in range(n_times):
        c = k * q
        if c - p < 0:
            if c + 2 * p > n_int:
                raise ValueError("forward stencil exceeds [0, stop]")
            out[k] = (-3.0 * fine[c] + 4.0 * fine[c + p] - fine[c + 2 * p]) / (2.0 * h)
            kinds.append("forward")
        elif c + p > n_int:
            if c - 2 * p < 0:
                raise ValueError("backward stencil exceeds [0, stop]")
            out[k] = (3.0 * fine[c] - 4.0 * fine[c - p] + fine[c - 2 * p]) / (2.0 * h)
            kinds.append("backward")
        else:
            out[k] = (fine[c + p] - fine[c - p]) / (2.0 * h)
            kinds.append("central")
    return out, kinds


def max_rel_by_species(a: np.ndarray, b: np.ndarray) -> float:
    """max over species j of max|a - b|[..., j] / max|b|[..., j] (0 when both are 0)."""
    worst = 0.0
    for j in range(b.shape[-1]):
        diff = float(np.max(np.abs(a[..., j] - b[..., j]))) if b[..., j].size else 0.0
        scale = float(np.max(np.abs(b[..., j]))) if b[..., j].size else 0.0
        value = diff / scale if scale > 0 else (0.0 if diff == 0 else float("inf"))
        worst = max(worst, value)
    return worst


# ---------------------------------------------------------------------------------------------
# Generators: each returns {model_id: (record, t, X, dXdt)} and a dict of level-wide details.


def gen_n(lv, seed, models, ctrl_meta, ctrl):
    N = lv["N"]
    out = {}
    for model in models:
        mid = model["model_id"]
        rec, a = ctrl_meta["models"][mid], ctrl[mid]
        kept = list(rec["kept_draw_indices"][:N])
        draws = kept[-1] + 1
        failed = [f for f in rec["failed_draw_indices"] if f < draws]
        record = base_record(model, rec)
        record.update({"draws": draws, "failures": len(failed), "replicates": N, "shortfall": 0,
                       "kept_draw_indices": kept, "failed_draw_indices": failed,
                       "seed": rec.get("seed"),
                       "derivation": f"first {N} replicates of the control sample"})
        out[mid] = (record, a["t"].copy(), a["X"][:N].copy(), a["dXdt"][:N].copy())
    return out, {}


def gen_p(lv, seed, models, ctrl_meta, ctrl):
    out = {}
    for model, child in zip(models, seed_children(seed, len(models))):
        rng = np.random.default_rng(child)
        record, t, X, dXdt = generate_model(model, lv["P"], N0, M0, rng)
        record["seed"] = seed_record(child)
        out[model["model_id"]] = (record, t, X, dXdt)
    return out, {}


def _simulated_axis(lv, seed, models, ctrl_meta, ctrl, t_of):
    out = {}
    for model, child in zip(models, seed_children(seed, len(models))):
        mid = model["model_id"]
        rec, a = ctrl_meta["models"][mid], ctrl[mid]
        sim = ModelSimulator(model)
        t = t_of(float(model["stop"]))
        sim_rec, states, _rows = simulate_level(sim, child, rec, a["X"], t)
        R, S = len(states), len(sim.species)
        X = np.array(states, dtype=float).reshape(R, len(t), S)
        dXdt = np.empty_like(X)
        for r in range(R):
            for k in range(len(t)):
                dXdt[r, k] = sim.rates(t[k], X[r, k])
        record = base_record(model, rec)
        record.update(sim_rec)
        record["seed"] = seed_record(child)
        out[mid] = (record, t, X, dXdt)
    return out


def gen_m(lv, seed, models, ctrl_meta, ctrl):
    M = lv["M"]
    return _simulated_axis(lv, seed, models, ctrl_meta, ctrl,
                           lambda stop: np.linspace(0.0, stop, M)), {}


def gen_window(lv, seed, models, ctrl_meta, ctrl):
    d = lv["d"]
    return _simulated_axis(lv, seed, models, ctrl_meta, ctrl,
                           lambda stop: np.linspace(0.0, stop / d, M0)), {}


def gen_noise(lv, seed, models, ctrl_meta, ctrl):
    sigma = lv["sigma"]
    out = {}
    for i, model in enumerate(models):
        mid = model["model_id"]
        rec, a = ctrl_meta["models"][mid], ctrl[mid]
        ss = np.random.SeedSequence(entropy=seed, spawn_key=(NOISE_SPAWN_BRANCH, i))
        e = np.random.default_rng(ss).standard_normal(a["X"].shape)
        X = a["X"] * (1.0 + sigma * e)
        record = base_record(model, rec)
        record.update({k: rec[k] for k in ("draws", "failures", "replicates", "shortfall",
                                           "draw_cap", "kept_draw_indices",
                                           "failed_draw_indices", "failure_reasons")
                       if k in rec})
        record["seed"] = rec.get("seed")
        record["noise_seed"] = {"entropy": ss.entropy, "spawn_key": list(ss.spawn_key),
                                "bit_generator": "PCG64",
                                "draw": "default_rng(SeedSequence(entropy, spawn_key))"
                                        ".standard_normal(X.shape)"}
        record["states_made_negative"] = int(np.sum((X < 0) & (a["X"] > 0)))
        out[mid] = (record, a["t"].copy(), X, a["dXdt"].copy())
    return out, {}


def gen_deriv(lv, seed, models, ctrl_meta, ctrl):
    frac = lv["frac"]
    p, q = frac.numerator, frac.denominator
    out, details = {}, {"p": p, "q": q, "fine_grid_points": (M0 - 1) * q + 1}
    kinds_seen = None
    for model, child in zip(models, seed_children(seed, len(models))):
        mid = model["model_id"]
        rec, a = ctrl_meta["models"][mid], ctrl[mid]
        stop = float(model["stop"])
        t_ctrl = a["t"]
        if not np.array_equal(np.linspace(0.0, stop, M0), t_ctrl):
            raise SystemExit(f"{mid}: control t differs from linspace(0, stop, {M0})")
        t_fine = np.linspace(0.0, stop, (M0 - 1) * q + 1)
        h = p * stop / ((M0 - 1) * q)
        sim = ModelSimulator(model)
        sim_rec, states, rows = simulate_level(sim, child, rec, a["X"], t_fine)
        S = len(sim.species)
        X, dXdt, coarse_ctrl, ctrl_rows = [], [], [], []
        for fine, row in zip(states, rows):
            coarse = fine[::q]
            target, kinds = fd_targets(fine, p, q, h)
            if kinds_seen is None:
                kinds_seen = kinds
            if row is None:
                X.append(coarse)
            else:
                X.append(a["X"][row])
                coarse_ctrl.append(coarse)
                ctrl_rows.append(row)
            dXdt.append(target)
        R = len(X)
        X = np.array(X, dtype=float).reshape(R, M0, S)
        dXdt = np.array(dXdt, dtype=float).reshape(R, M0, S)
        record = base_record(model, rec)
        record.update(sim_rec)
        record["seed"] = seed_record(child)
        record["h"] = h
        record["control_rows_used"] = ctrl_rows
        record["fine_grid_max_rel_diff_vs_control_X"] = (
            max_rel_by_species(np.array(coarse_ctrl), a["X"][ctrl_rows]) if ctrl_rows else None)
        record["fine_grid_max_abs_time_diff"] = float(np.max(np.abs(t_fine[::q] - t_ctrl)))
        out[mid] = (record, t_ctrl.copy(), X, dXdt)
    if kinds_seen is not None:
        details["stencil_counts"] = {k: kinds_seen.count(k)
                                     for k in ("forward", "central", "backward")}
        details["stencil_by_time_index"] = kinds_seen
    return out, details


GENERATORS = {"n": gen_n, "p": gen_p, "m": gen_m, "noise": gen_noise, "deriv": gen_deriv,
              "window": gen_window}

TRANSFORM = {
    "n": "first N replicates of the control sample (X[:N], dXdt[:N], t unchanged)",
    "p": "srcontrol.synth.generate_model with P = 50/d, N = 10, M = 51, rng = default_rng("
         "SeedSequence(seed).spawn(10)[i])",
    "m": "control kept draws (replayed x0) simulated on linspace(0, stop, M); dXdt from roadrunner "
         "rates; replacement after the control's last draw index, cap 100 draws",
    "noise": "X = X_control * (1 + sigma * e), e = default_rng(SeedSequence(entropy=seed, "
             "spawn_key=(10, i))).standard_normal(X.shape); dXdt, t unchanged",
    "deriv": "control kept draws (replayed x0) simulated on linspace(0, stop, 50q + 1); central "
             "difference (x(t+h) - x(t-h))/(2h), one-sided second order where t - h < 0 or "
             "t + h > stop; X = control X, t = control t; replacement as for m",
    "window": "control kept draws (replayed x0) simulated on linspace(0, stop/d, 51); dXdt from "
              "roadrunner rates; replacement as for m",
}


# ---------------------------------------------------------------------------------------------


class Context:
    def __init__(self, argv):
        self.manifest_hash = _manifest_hash()
        print(f"manifest_hash {self.manifest_hash}", flush=True)
        self.generator_sha256 = sha256_file(GENERATOR_PATH)
        self.synth_sha256 = sha256_file(SYNTH_PATH)
        print(f"generator sha256 {self.generator_sha256}", flush=True)
        self.models = models_without_equations()
        self.command = " ".join([".venv/bin/python -m srcontrol.perturb"] + list(argv))
        # Keep the RoadRunner referenced while its integrator is read (a temporary crashes).
        probe = roadrunner.RoadRunner(str(DATA_DIR / self.models[0]["sbml_path"]))
        integrator = probe.getIntegrator()
        self.integrator = {
            "name": integrator.getName(),
            "settings": {k: integrator.getValue(k) for k in integrator.getSettings()},
            "changed_from_default": False,
        }
        del integrator, probe


def generate(lv: dict, seed: int, ctx: Context, root: Path, control_check: bool = False):
    """Generate one level sample under root/<level>/data/s<seed>; returns (sample dir, per model
    outputs, control dir, control meta, control arrays, details)."""
    level_dir = root / lv["level_name"]
    sample_dir = level_dir / "data" / f"s{seed}"
    if (sample_dir / "meta.json").exists():
        raise SystemExit(f"{rel(sample_dir)}/meta.json exists; remove it to regenerate")
    cdir, ctrl_meta, ctrl = load_control(seed, ctx.models, ctx.manifest_hash)
    per_model, details = GENERATORS[lv["axis"]](lv, seed, ctx.models, ctrl_meta, ctrl)

    sample_dir.mkdir(parents=True, exist_ok=True)
    models_meta = {}
    for mid, (record, t, X, dXdt) in per_model.items():
        record["t_end"] = float(t[-1])
        np.savez(sample_dir / f"{mid}.npz", t=t, X=X, dXdt=dXdt,
                 species=np.array(record["species"], dtype=np.str_))
        models_meta[mid] = record
        short = "" if record["replicates"] == lv["N"] else f" SHORTFALL {lv['N'] - record['replicates']}"
        print(f"{mid}: draws {record['draws']} failures {record['failures']} "
              f"replicates {record['replicates']}{short}", flush=True)

    value = {k: v for k, v in lv["value"].items()}
    meta = {
        "command": ctx.command,
        "seed": seed,
        "P": lv["P"],
        "N": lv["N"],
        "M": lv["M"],
        "manifest_hash": ctx.manifest_hash,
        "manifest_verified": "data/verify_manifest.py exit 0 at generation",
        "roadrunner_version": roadrunner.__version__,
        "integrator": ctx.integrator,
        "seed_derivation": ("numpy.random.SeedSequence(seed).spawn(10); child i belongs to the "
                            "i-th stratum A model in data/models.json order; each draw takes "
                            "rng.uniform(-P/100, P/100, size=S) from default_rng(child i); draw "
                            "indices count from 0"),
        "perturbation": {
            "axis": lv["axis"],
            "level_name": lv["level_name"],
            "value": value,
            "severity": lv["severity"],
            "midpoint_severity": lv["midpoint_severity"],
            "range_limit": lv["range_limit"],
            "transform": TRANSFORM[lv["axis"]],
            "generator": rel(GENERATOR_PATH),
            "generator_sha256": ctx.generator_sha256,
            "synth_sha256": ctx.synth_sha256,
            "command": ctx.command,
            "control_check_sample": control_check,
            "source_control_sample": {"path": rel(cdir), "seed": ctrl_meta["seed"],
                                      "P": ctrl_meta["P"], "N": ctrl_meta["N"],
                                      "M": ctrl_meta["M"],
                                      "manifest_hash": ctrl_meta["manifest_hash"]},
            "details": details,
        },
        "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)"},
        "models": models_meta,
    }
    write_json(sample_dir / "meta.json", meta)
    write_level_json(level_dir, lv, seed, sample_dir, ctx)
    print(f"wrote {rel(sample_dir)}", flush=True)
    return sample_dir, per_model, cdir, ctrl_meta, ctrl, details


def write_level_json(level_dir: Path, lv: dict, seed: int, sample_dir: Path, ctx: Context) -> None:
    path = level_dir / "level.json"
    fixed = {"axis": lv["axis"], "level_name": lv["level_name"], "value": lv["value"],
             "severity": lv["severity"], "midpoint_severity": lv["midpoint_severity"],
             "range_limit": lv["range_limit"], "manifest_hash": ctx.manifest_hash,
             "generator_sha256": ctx.generator_sha256}
    if path.exists():
        doc = json.loads(path.read_text())
        for key, val in json.loads(json.dumps(_clean(fixed), default=_json_default)).items():
            if doc.get(key) != val:
                raise SystemExit(f"{rel(path)}: {key} = {doc.get(key)!r} differs from {val!r}; "
                                 f"remove the level directory to regenerate")
    else:
        doc = dict(fixed, samples={})
    doc["samples"][f"s{seed}"] = rel(sample_dir)
    doc["samples"] = dict(sorted(doc["samples"].items()))
    write_json(path, doc)


# ---------------------------------------------------------------------------------------------
# Control-value checks.


def _compare(per_model, ctrl_meta, ctrl) -> tuple[dict, float, list[str]]:
    rows, worst, problems = {}, 0.0, []
    for mid, (record, t, X, dXdt) in per_model.items():
        a, rec = ctrl[mid], ctrl_meta["models"][mid]
        row = {"t_identical": bool(np.array_equal(t, a["t"])),
               "shape_equal": X.shape == a["X"].shape and dXdt.shape == a["dXdt"].shape,
               "kept_draw_indices_equal": record["kept_draw_indices"] == rec["kept_draw_indices"],
               "draws_failures_replicates": [record["draws"], record["failures"],
                                             record["replicates"]],
               "control_draws_failures_replicates": [rec["draws"], rec["failures"],
                                                     rec["replicates"]]}
        if row["shape_equal"]:
            row["X_max_rel"] = max_rel_by_species(X, a["X"])
            row["dXdt_max_rel"] = max_rel_by_species(dXdt, a["dXdt"])
            row["X_identical"] = bool(np.array_equal(X, a["X"]))
            row["dXdt_identical"] = bool(np.array_equal(dXdt, a["dXdt"]))
            worst = max(worst, row["X_max_rel"], row["dXdt_max_rel"])
            if row["X_max_rel"] > CHECK_THRESHOLD or row["dXdt_max_rel"] > CHECK_THRESHOLD:
                problems.append(f"{mid}: max rel X {row['X_max_rel']:.3g} dXdt "
                                f"{row['dXdt_max_rel']:.3g} > {CHECK_THRESHOLD:g}")
        else:
            worst = float("inf")
            problems.append(f"{mid}: shape {X.shape} vs control {a['X'].shape}")
        if not row["t_identical"]:
            problems.append(f"{mid}: t differs from control t")
        if not row["kept_draw_indices_equal"]:
            problems.append(f"{mid}: kept_draw_indices differ from control")
        rows[mid] = row
    return rows, worst, problems


def check_simple(axis: str, ctx: Context) -> dict:
    lv = parse_level(axis, CONTROL_VALUE[axis])
    per_seed, all_problems, overall = {}, [], 0.0
    for seed in CONTROL_SEEDS:
        sample_dir, per_model, _cdir, ctrl_meta, ctrl, _ = generate(lv, seed, ctx, CHECK_DIR / axis,
                                                                    control_check=True)
        rows, worst, problems = _compare(per_model, ctrl_meta, ctrl)
        per_seed[f"s{seed}"] = {"sample": rel(sample_dir), "max_rel_X_dXdt": worst,
                                "models": rows, "problems": problems}
        overall = max(overall, worst)
        all_problems += [f"s{seed} {p}" for p in problems]
    check_failed = bool(all_problems)
    return {"level": lv["level_name"], "value": lv["value"],
            "rule": f"fails if X or dXdt differs from the control sample by more than "
                    f"{CHECK_THRESHOLD:g} relative (per species max|a-b| / max|control|), if t or the "
                    f"array shapes differ, or if kept_draw_indices differ",
            "threshold": CHECK_THRESHOLD, "max_rel_over_seeds": overall, "seeds": per_seed,
            "problems": all_problems, "failed": check_failed,
            "statement": (f"control-value check {'failed' if check_failed else 'passed'} for axis {axis}: max relative "
                          f"difference of X and dXdt over s80007-s80009 = {overall:.3g} "
                          f"(threshold {CHECK_THRESHOLD:g}); problems: {len(all_problems)}")}


def check_n(ctx: Context) -> dict:
    lv = parse_level("n", CONTROL_VALUE["n"])
    per_seed, problems = {}, []
    for seed in CONTROL_SEEDS:
        sample_dir, per_model, _cdir, ctrl_meta, ctrl, _ = generate(lv, seed, ctx, CHECK_DIR / "n",
                                                                    control_check=True)
        seed_rows = {"sample": rel(sample_dir), "N10": {}, "first_N": {}}
        for mid, (record, t, X, dXdt) in per_model.items():
            a, rec = ctrl[mid], ctrl_meta["models"][mid]
            ok = {"t": bool(np.array_equal(t, a["t"])), "X": bool(np.array_equal(X, a["X"])),
                  "dXdt": bool(np.array_equal(dXdt, a["dXdt"])),
                  "draws_failures_replicates_indices": all(
                      record[k] == rec[k] for k in ("draws", "failures", "replicates",
                                                    "kept_draw_indices", "failed_draw_indices"))}
            seed_rows["N10"][mid] = ok
            problems += [f"s{seed} {mid} N=10: {k} differs" for k, v in ok.items() if not v]
        for N in range(1, N0):
            sub, _ = gen_n(parse_level("n", str(N)), seed, ctx.models, ctrl_meta, ctrl)
            flags = {}
            for mid, (record, t, X, dXdt) in sub.items():
                a, rec = ctrl[mid], ctrl_meta["models"][mid]
                good = (np.array_equal(X, a["X"][:N]) and np.array_equal(dXdt, a["dXdt"][:N])
                        and np.array_equal(t, a["t"])
                        and record["draws"] == rec["kept_draw_indices"][N - 1] + 1)
                flags[mid] = bool(good)
                if not good:
                    problems.append(f"s{seed} {mid} N={N}: not the first N control replicates")
            seed_rows["first_N"][f"N{N}"] = all(flags.values())
        per_seed[f"s{seed}"] = seed_rows
    check_failed = bool(problems)
    return {"level": lv["level_name"], "value": lv["value"],
            "rule": "fails if the N = 10 sample is not identical to the control sample (t, X, "
                    "dXdt, draw counts and indices), or if for any N in 1..9 the generated X, "
                    "dXdt are not X[:N], dXdt[:N] of the control with t unchanged",
            "seeds": per_seed, "problems": problems, "failed": check_failed,
            "statement": (f"control-value check {'failed' if check_failed else 'passed'} for axis n: N = 10 identical "
                          f"to control and N = 1..9 equal to the first N control replicates in "
                          f"s80007-s80009; problems: {len(problems)}")}


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(v)))) if v.size else float("nan")


def check_deriv(ctx: Context) -> dict:
    rtol = float(ctx.integrator["settings"]["relative_tolerance"])
    atol = float(ctx.integrator["settings"]["absolute_tolerance"])
    lo, hi = DERIV_RATIO_BAND
    levels = [parse_level("deriv", v) for v in DERIV_CHECK_VALUES]
    per_seed, problems, faster, floor_steps = {}, [], [], []
    for seed in CONTROL_SEEDS:
        errors = {}      # (mid, species) -> list of rel RMS per level
        floors = {}
        grad_rows = {}
        fine_rows = {}
        samples = {}
        for lv in levels:
            sample_dir, per_model, _cdir, ctrl_meta, ctrl, _ = generate(
                lv, seed, ctx, CHECK_DIR / "deriv", control_check=True)
            samples[lv["level_name"]] = rel(sample_dir)
            for mid, (record, t, X, dXdt) in per_model.items():
                a = ctrl[mid]
                rows = record["control_rows_used"]
                # Replicates that came from control rows are the first len(rows) entries.
                fd = dXdt[:len(rows)]
                ref = a["dXdt"][rows]
                xs = a["X"][rows]
                h = record["h"]
                fine_rows.setdefault(mid, {})[lv["level_name"]] = {
                    "max_rel_state_diff": record["fine_grid_max_rel_diff_vs_control_X"],
                    "control_rows_used": len(rows), "replicates": record["replicates"],
                    "draws": record["draws"], "failures": record["failures"]}
                for j, sp in enumerate(record["species"]):
                    scale = _rms(ref[..., j])
                    err = _rms(fd[..., j] - ref[..., j])
                    rel_err = err / scale if scale > 0 else err
                    floor = _rms(rtol * np.abs(xs[..., j]) + atol) / h
                    floor_rel = floor / scale if scale > 0 else floor
                    errors.setdefault((mid, sp), []).append(rel_err)
                    floors.setdefault((mid, sp), []).append(floor_rel)
                if lv["frac"] == 1:
                    g = np.gradient(a["X"], a["t"], axis=1, edge_order=2)
                    diff = np.abs(fd - g[rows])
                    grad_rows[mid] = {
                        "max_abs_diff": float(np.max(diff)),
                        "max_abs_diff_over_max_abs_dXdt": float(np.max(diff) /
                                                                np.max(np.abs(ref)))}
        eq_rows = []
        for (mid, sp), errs in errors.items():
            fl = floors[(mid, sp)]
            steps = []
            for s in range(len(errs) - 1):
                ea, eb = errs[s], errs[s + 1]
                ratio = ea / eb if eb > 0 else float("inf")
                if lo <= ratio <= hi:
                    kind = "second_order"
                elif ratio > hi:
                    kind = "faster_than_second_order"
                elif eb <= DERIV_FLOOR_FACTOR * fl[s + 1]:
                    kind = "floor"
                else:
                    kind = "not_second_order"
                steps.append({"from": levels[s]["level_name"], "to": levels[s + 1]["level_name"],
                              "ratio": ratio, "class": kind})
                tag = f"s{seed} {mid}:{sp} {levels[s]['level_name']}->{levels[s + 1]['level_name']}"
                if kind == "not_second_order":
                    problems.append(f"{tag} ratio {ratio:.3g}, error {eb:.3g} > "
                                    f"{DERIV_FLOOR_FACTOR:g} x floor {fl[s + 1]:.3g}")
                elif kind == "faster_than_second_order":
                    faster.append(f"{tag} ratio {ratio:.3g}")
                elif kind == "floor":
                    floor_steps.append(f"{tag} ratio {ratio:.3g}")
            eq_rows.append({"equation": f"{mid}:{sp}",
                            "rel_rms": dict(zip([lv["level_name"] for lv in levels], errs)),
                            "floor_rel": dict(zip([lv["level_name"] for lv in levels], fl)),
                            "steps": steps})
        per_seed[f"s{seed}"] = {"samples": samples, "equations": eq_rows,
                                "gradient_hdt1": grad_rows, "fine_grid": fine_rows}
    check_failed = bool(problems)
    grad_max = max(r["max_abs_diff"] for s in per_seed.values()
                   for r in s["gradient_hdt1"].values())
    first_ratios = [st["ratio"] for s in per_seed.values() for e in s["equations"]
                    for st in e["steps"] if st["from"] == "h1"]
    second_ratios = [st["ratio"] for s in per_seed.values() for e in s["equations"]
                     for st in e["steps"] if st["from"] == "h0.1"]
    return {"levels": [lv["level_name"] for lv in levels],
            "rule": (f"per equation, relative RMS of FD target minus control dXdt over control "
                     f"replicates and times; a step h -> h/10 is second order if the error falls "
                     f"by a factor in [{lo:g}, {hi:g}]; a smaller factor is attributed to the "
                     f"integration floor if the error at h/10 is <= {DERIV_FLOOR_FACTOR:g} x "
                     f"RMS(rtol |x| + atol)/(h/10)/RMS(dXdt) (rtol {rtol:g}, atol {atol:g}); any "
                     f"other step fails the check; a factor above {hi:g} is reported and does not fail it"),
            "seeds": per_seed, "problems": problems, "faster_than_second_order": faster,
            "floor_steps": floor_steps, "failed": check_failed,
            "ratio_h1_to_h0.1": {"min": min(first_ratios), "median": float(np.median(first_ratios)),
                                 "max": max(first_ratios), "count": len(first_ratios)},
            "ratio_h0.1_to_h0.01": {"min": min(second_ratios),
                                    "median": float(np.median(second_ratios)),
                                    "max": max(second_ratios), "count": len(second_ratios)},
            "gradient_hdt1_max_abs_diff": grad_max,
            "statement": (f"control-value check {'failed' if check_failed else 'passed'} for axis deriv: error ratio "
                          f"h1->h0.1 min {min(first_ratios):.3g} median "
                          f"{np.median(first_ratios):.3g} max {max(first_ratios):.3g}; h0.1->h0.01 "
                          f"min {min(second_ratios):.3g} median {np.median(second_ratios):.3g} "
                          f"max {max(second_ratios):.3g}; steps not second order and not at the "
                          f"floor: {len(problems)}; at the floor: {len(floor_steps)}; faster than "
                          f"second order: {len(faster)}; max abs difference from numpy.gradient at "
                          f"hdt=1: {grad_max:.3g}")}


def check_control(axis: str, ctx: Context) -> dict:
    if axis == "n":
        result = check_n(ctx)
    elif axis == "deriv":
        result = check_deriv(ctx)
    else:
        result = check_simple(axis, ctx)
    result = {"axis": axis, "command": ctx.command,
              "manifest_hash": ctx.manifest_hash,
              "manifest_verified": "data/verify_manifest.py exit 0 at check",
              "generator": rel(GENERATOR_PATH), "generator_sha256": ctx.generator_sha256,
              "control_samples": {f"s{s}": rel(control_dir(s)) for s in CONTROL_SEEDS},
              **result}
    write_json(CHECK_DIR / f"{axis}.json", result)
    lines = [f"Control-value checks (srcontrol.perturb); generator sha256 per axis file", ""]
    for ax in AXES:
        path = CHECK_DIR / f"{ax}.json"
        if path.exists():
            doc = json.loads(path.read_text())
            lines.append(f"{ax}: {'FAILED' if doc['failed'] else 'passed'} "
                         f"(generator {doc['generator_sha256'][:12]}) {doc['statement']}")
            for prob in doc.get("problems", [])[:20]:
                lines.append(f"    {prob}")
        else:
            lines.append(f"{ax}: not run")
    (CHECK_DIR / "summary.txt").write_text("\n".join(lines) + "\n")
    print(result["statement"], flush=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.perturb", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--axis", required=True, choices=AXES)
    parser.add_argument("--level", help="level value: N, d, M, sigma, hdt or d for the axis")
    parser.add_argument("--seed", type=int, help="root seed of the control sample (80007-80009)")
    parser.add_argument("--check-control", action="store_true",
                        help="run the generator at the control value for seeds 80007-80009 and compare")
    args = parser.parse_args(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if args.check_control:
        if args.level is not None or args.seed is not None:
            parser.error("--check-control takes no --level or --seed")
    else:
        if args.level is None or args.seed is None:
            parser.error("--level and --seed are required without --check-control")
        try:
            lv = parse_level(args.axis, args.level)
        except ValueError as exc:
            parser.error(str(exc))
        if lv["is_control"]:
            parser.error(f"{lv['level_name']} is the control value; use --check-control")
        if not (control_dir(args.seed) / "meta.json").exists():
            parser.error(f"no control sample {rel(control_dir(args.seed))}")

    ctx = Context(argv_list)
    if args.check_control:
        result = check_control(args.axis, ctx)
        return 0 if not result["failed"] else 2
    generate(lv, args.seed, ctx, PERTURB_DIR / args.axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
