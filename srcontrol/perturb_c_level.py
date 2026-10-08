"""perturb-c level generator for axes n, m, noise and estimator.

    .venv/bin/python -m srcontrol.perturb_c_level write --axis <n|m|noise|estimator> --value <v> \\
        [--level-name <name>]
        # writes runs/perturb-c/<axis>/<level>/{data,data-bm}/s<seed>/<model>.npz + meta.json and
        # runs/perturb-c/<axis>/<level>/level.json
    .venv/bin/python -m srcontrol.perturb_c_target_error --level runs/perturb-c/<axis>/<level>
        # (existing module, unchanged) <level>/target_error.json for the 8 data/models.json models
    .venv/bin/python -m srcontrol.perturb_c_level target-error-bm --level runs/perturb-c/<axis>/<level>
        # <level>/data-bm/target_error.json for BIOMD0000001047 and BIOMD0000000900 by
        # srcontrol.perturb_c_bm_control.target_error (imported, unchanged)
    .venv/bin/python -m srcontrol.perturb_c_level check-target-error --level runs/perturb-c/<axis>/<level>
        # compares both level target_error files with the control's, per (sample, equation)

Control: runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin. P = 25, N = 10, M = 1601
uniform times on [0, stop], central_h1 (srcontrol.estimate central_operator) on the full grid, then
row set no_t0_thin t[4::4]. Model set: the eight data/models.json models MODELS_DATA (written under
data/) and the BioModels candidates MODELS_BM (written under data-bm/). Full-grid sources:
runs/perturb-c/control/pilot/samples/p25-n10-m1601-s<seed> and
runs/perturb-c/control/bm-screen/samples/p25-n10-m1601-s<seed>.

Each level changes one property of the control:

  n          N in 1..10: t, X[:N], dXdt[:N] of the stored control sample (a replicate slice).
  m          M with (M - 1) | 1600: states at full-grid indices 0, q', ..., 1600, q' = 1600/(M-1);
             central_h1 = central_operator(M) on that grid; retained rows k, 2k, ..., M-1 of the
             M-grid, k = max(1, (M-1)/400) (declared extension of no_t0_thin). M_MIN = 3.
  noise      sigma >= 0: X_sigma = X_full (1 + sigma e) on the full 1601 grid, e ~ N(0, 1) from
             default_rng(SeedSequence(entropy=root seed, spawn_key=(NOISE_SPAWN_BRANCH, i)))
             .standard_normal(X_full.shape); NOISE_SPAWN_BRANCH read from srcontrol/perturb.py as
             text (ast; that module is not imported); i = data/models.json index, or 20 + the
             candidates_gate.json order index for a BioModels candidate. central_h1 on the noisy
             full grid, then t[4::4]; stored X is the noisy sliced X.
  estimator  integer q = h/dt on the full grid: central (x[k+q] - x[k-q]) / (2 q dt) where
             q <= k <= 1600 - q, forward (-3x[k] + 4x[k+q] - x[k+2q]) / (2 q dt) where k < q,
             backward (x[k-2q] - 4x[k-q] + 3x[k]) / (2 q dt) where k > 1600 - q; a row whose
             stencil leaves [0, 1600] is undefined (nan). q = 1 equals central_operator(1601)
             (asserted). Retained rows t[4::4].

Every estimator forms its target from the sample's own times only. The
generator reads no deposited equation: model ids, strata and species come from
data/models.json model_id/stratum and the npz species arrays. Only target-error-bm and
check-target-error (threshold calibration code) read deposited_rhs, through the imported target-error
modules. Imports neither pysr nor roadrunner (asserted).

Provenance: data/verify_manifest.py and the runs/perturb-c/models/ manifest hash in level.json and every
meta.json; root seeds and every noise seed per sample and model; sha256 of this module and of
every reused module (SCRIPT_FILES).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.estimate import ESTIMATOR_RANDOMNESS, Estimator, central_operator, specs
from srcontrol.gap_report import verify_manifest
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

OUT_ROOT = REPO_ROOT / "runs" / "perturb-c"
CONTROL_DIR = OUT_ROOT / "control"
CONFIG_ID = "cd-p25-n10-m1601-no_t0_thin"
CONTROL_LEVEL = CONTROL_DIR / CONFIG_ID
FULL_DATA = CONTROL_DIR / "pilot" / "samples"
FULL_BM = CONTROL_DIR / "bm-screen" / "samples"
GATE = OUT_ROOT / "models" / "candidates_gate.json"
PERTURB_PY = REPO_ROOT / "srcontrol" / "perturb.py"
ROOT_SEEDS = (80007, 80008, 80009)
MODELS_DATA = ("BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
               "BIOMD0000000413", "BIOMD0000001023", "BIOMD0000000891", "BIOMD0000000897")
MODELS_BM = ("BIOMD0000001047", "BIOMD0000000900")
MODELS_MANIFEST_HASH = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"
P_C, N_C, M_C, K_C, THIN = 25, 10, 1601, 4, 400
M_MIN = 3
AXES = ("n", "m", "noise", "estimator")
CONTROL_VALUE = {"n": 10, "m": 1601, "noise": 0.0, "estimator": 1}
SPEC = next(s for s in specs() if s["id"] == "central_h1")
SCRIPT_FILES = ("srcontrol/perturb_c_level.py", "srcontrol/estimate.py", "srcontrol/perturb_c_synth.py",
            "srcontrol/perturb_c_bm_synth.py", "srcontrol/perturb_c_control.py",
            "srcontrol/perturb_c_control_ext.py", "srcontrol/perturb_c_bm_control.py",
            "srcontrol/perturb_c_target_error.py", "srcontrol/perturb_target_error.py",
            "srcontrol/perturb.py", "srcontrol/perturb_c_models_pin.py")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2) + "\n")


def script_hashes() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def noise_spawn_branch() -> int:
    """NOISE_SPAWN_BRANCH from srcontrol/perturb.py, read as text (the module is not imported)."""
    tree = ast.parse(PERTURB_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                                                t.id == "NOISE_SPAWN_BRANCH" for t in node.targets):
            return int(ast.literal_eval(node.value))
    raise SystemExit("NOISE_SPAWN_BRANCH not found in srcontrol/perturb.py")


def model_index_tables() -> tuple[dict, dict]:
    """(data/models.json index, stratum) per data model and candidates_gate order index per BM model.
    Only model_id, stratum and the gate order list are read (no equations, no deposited_rhs)."""
    raw = json.loads(MODELS_PATH.read_text())["models"]
    data_idx = {m["model_id"]: (i, m["stratum"]) for i, m in enumerate(raw)}
    order = json.loads(GATE.read_text())["order"]
    bm_idx = {mid: order.index(mid) for mid in MODELS_BM}
    return data_idx, bm_idx


def draw_index(mid: str, tables: tuple[dict, dict]) -> int:
    data_idx, bm_idx = tables
    return data_idx[mid][0] if mid in MODELS_DATA else 20 + bm_idx[mid]


def group(mid: str) -> str:
    return "data" if mid in MODELS_DATA else "data-bm"


def full_source(mid: str, seed: int) -> Path:
    root = FULL_DATA if mid in MODELS_DATA else FULL_BM
    return root / f"p{P_C}-n10-m{M_C}-s{seed}"


def control_sample(mid: str, seed: int) -> Path:
    return CONTROL_LEVEL / group(mid) / f"s{seed}"


def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {"t": np.asarray(z["t"], dtype=float), "X": np.asarray(z["X"], dtype=float),
                "dXdt": np.asarray(z["dXdt"], dtype=float) if "dXdt" in z else None,
                "species": [str(s) for s in z["species"]]}


def load_full(mid: str, seed: int) -> dict:
    """Full 1601-point source arrays (first N_C replicates) and the source meta record."""
    src = full_source(mid, seed)
    arr = load_npz(src / f"{mid}.npz")
    meta = json.loads((src / "meta.json").read_text())
    if arr["t"].size != M_C or arr["X"].shape[0] < N_C:
        raise SystemExit(f"{rel(src)}/{mid}: shape {arr['X'].shape}")
    arr["X"] = arr["X"][:N_C]
    arr["record"] = meta["models"][mid]
    arr["source"] = rel(src)
    return arr


def load_control(mid: str, seed: int) -> dict:
    return load_npz(control_sample(mid, seed) / f"{mid}.npz")


# ---------------------------------------------------------------------------------------------
# Estimators (sample's own times only; no deposited equation)
# ---------------------------------------------------------------------------------------------


def unit_span(t: np.ndarray) -> float:
    u = (t - t[0]) / (t[-1] - t[0])
    if not np.allclose(u, np.linspace(0.0, 1.0, t.size), rtol=0, atol=1e-12):
        raise ValueError("t is not uniform")
    return float(t[-1] - t[0])


_Q_CACHE: dict = {}


def step_operator(m: int, q: int) -> np.ndarray:
    """Derivative operator in u at step q (h = q du): interior central, one-sided second-order ends
    at step q; rows whose stencil leaves [0, m-1] are nan. q = 1 equals central_operator(m)."""
    key = (m, q)
    if key in _Q_CACHE:
        return _Q_CACHE[key]
    du = 1.0 / (m - 1)
    last = m - 1
    d = np.zeros((m, m))
    for k in range(m):
        if q <= k <= last - q:
            d[k, k - q], d[k, k + q] = -1.0, 1.0
        elif k < q:
            if k + 2 * q <= last:
                d[k, k], d[k, k + q], d[k, k + 2 * q] = -3.0, 4.0, -1.0
            else:
                d[k, :] = np.nan
        else:  # k > last - q
            if k - 2 * q >= 0:
                d[k, k - 2 * q], d[k, k - q], d[k, k] = 1.0, -4.0, 3.0
            else:
                d[k, :] = np.nan
    d = d / (2.0 * q * du)
    if q == 1 and not np.array_equal(d, central_operator(m)):
        raise AssertionError("step_operator(m, 1) differs from central_operator(m)")
    _Q_CACHE[key] = d
    return d


def defined_rows(m: int, q: int) -> np.ndarray:
    """Boolean per full-grid index: the step-q stencil lies inside [0, m-1]."""
    k = np.arange(m)
    last = m - 1
    central = (k >= q) & (k <= last - q)
    fwd = (k < q) & (k + 2 * q <= last)
    bwd = (k > last - q) & (k - 2 * q >= 0) & ~(k < q)
    return central | fwd | bwd


def apply_operator(d: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(d @ block) / span, the srcontrol.estimate.Estimator.derivative linear path."""
    span = unit_span(t)
    r, m, s = x.shape
    block = x.transpose(1, 0, 2).reshape(m, r * s)
    with np.errstate(invalid="ignore"):
        out = (d @ block) / span
    return out.reshape(m, r, s).transpose(1, 0, 2)


def central_h1(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return Estimator(SPEC, np.linspace(0.0, 1.0, t.size)).derivative(t, x)


def m_grid(m: int) -> tuple[int, int]:
    """(q', k) for axis m: full-grid stride and retained-row stride on the M-grid."""
    if m < M_MIN or (M_C - 1) % (m - 1):
        raise ValueError(f"M = {m}: need M >= {M_MIN} and (M - 1) | {M_C - 1}")
    qp = (M_C - 1) // (m - 1)
    k = max(1, (m - 1) // THIN)
    if (m - 1) > THIN and (m - 1) % THIN:
        raise ValueError(f"M = {m}: (M - 1) > {THIN} is not a multiple of {THIN}")
    return qp, k


def retained_full_indices(axis: str, value) -> np.ndarray:
    """Full-grid (1601) indices of the level's retained times."""
    if axis == "m":
        qp, k = m_grid(int(value))
        return np.arange(0, M_C, qp)[k::k]
    return np.arange(M_C)[K_C::K_C]


def noise_seed(seed: int, i: int, branch: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=seed, spawn_key=(branch, i))


def level_arrays(axis: str, value, mid: str, seed: int, tables, branch: int) -> dict:
    """Level arrays (t, X, dXdt sliced) for one (model, sample) plus provenance fields."""
    out = {"extra": {}}
    if axis == "n":
        n = int(value)
        if not 1 <= n <= N_C:
            raise ValueError(f"N = {n} outside [1, {N_C}]")
        c = load_control(mid, seed)
        full = load_full(mid, seed)
        out.update(t=c["t"], X=c["X"][:n], dXdt=c["dXdt"][:n], species=c["species"])
        re = central_h1(full["t"], full["X"][:n])[:, K_C::K_C, :]
        out["extra"]["reestimate_max_abs_diff_vs_stored_slice"] = float(np.max(np.abs(re - c["dXdt"][:n])))
        out["extra"]["reestimate_equal_to_stored_slice"] = bool(np.array_equal(re, c["dXdt"][:n]))
        out["source"] = rel(control_sample(mid, seed))
        rec = full["record"]
        kept = rec.get("kept_draw_indices")
        if kept is None and rec["failures"] == 0:
            kept = list(range(rec["replicates"]))
        if kept is not None:
            draws = int(kept[n - 1]) + 1
            out["dfr"] = {"draws": draws, "failures": draws - n, "replicates": n}
        else:
            out["dfr"] = {"draws": None, "failures": None, "replicates": n,
                          "note": "kept_draw_indices not recorded in the source; source draws "
                                  f"{rec['draws']}, failures {rec['failures']}"}
        out["record"] = rec
        out["derivation"] = (f"stored control sample {rel(control_sample(mid, seed))}: t, X[:{n}], "
                             f"dXdt[:{n}] (replicate slice)")
        return out
    full = load_full(mid, seed)
    t, x = full["t"], full["X"]
    out["record"] = full["record"]
    out["source"] = full["source"]
    out["dfr"] = {k: full["record"][k] for k in ("draws", "failures", "replicates")}
    out["species"] = full["species"]
    if axis == "m":
        m = int(value)
        qp, k = m_grid(m)
        idx = np.arange(0, M_C, qp)
        t_m, x_m = t[idx], x[:, idx, :]
        d = central_h1(t_m, x_m)
        out.update(t=t_m[k::k], X=x_m[:, k::k, :], dXdt=d[:, k::k, :])
        out["derivation"] = (f"full-grid states at indices 0, {qp}, ..., {M_C - 1} ({m} times); "
                             f"central_h1 on that {m}-point grid; retained M-grid rows {k}, "
                             f"{2 * k}, ..., {m - 1}")
        out["extra"].update(full_grid_stride=qp, retained_stride=k)
    elif axis == "noise":
        sigma = float(value)
        if sigma < 0:
            raise ValueError("sigma < 0")
        i = draw_index(mid, tables)
        ss = noise_seed(seed, i, branch)
        e = np.random.default_rng(ss).standard_normal(x.shape)
        xn = x * (1.0 + sigma * e)
        d = central_h1(t, xn)
        out.update(t=t[K_C::K_C], X=xn[:, K_C::K_C, :], dXdt=d[:, K_C::K_C, :])
        out["extra"]["noise_seed"] = {"entropy": ss.entropy, "spawn_key": list(ss.spawn_key),
                                      "bit_generator": "PCG64",
                                      "draw": "default_rng(SeedSequence(entropy, spawn_key))"
                                              ".standard_normal(X_full.shape)",
                                      "X_full_shape": list(x.shape)}
        out["extra"]["sign_flipped_full_grid_entries"] = int(np.sum(1.0 + sigma * e <= 0))
        out["derivation"] = (f"X_full (1 + {sigma!r} e) on the full {M_C}-point grid; central_h1 on "
                             f"the noisy full grid; t[{K_C}::{K_C}]; stored X is the noisy slice")
    elif axis == "estimator":
        q = int(value)
        if q < 1 or q != value:
            raise ValueError("q must be a positive integer")
        d = apply_operator(step_operator(M_C, q), t, x)
        out.update(t=t[K_C::K_C], X=x[:, K_C::K_C, :], dXdt=d[:, K_C::K_C, :])
        ok = defined_rows(M_C, q)[K_C::K_C]
        out["extra"]["retained_rows_defined"] = bool(ok.all())
        out["derivation"] = (f"central difference at h = {q} dt on the full {M_C}-point grid, "
                             f"one-sided second-order ends at step {q}; t[{K_C}::{K_C}]")
    else:
        raise ValueError(axis)
    return out


# ---------------------------------------------------------------------------------------------
# Level writing
# ---------------------------------------------------------------------------------------------


def default_level_name(axis: str, value) -> str:
    return {"n": lambda v: f"n{int(v)}", "m": lambda v: f"m{int(v)}",
            "noise": lambda v: f"sigma{float(v):.6g}", "estimator": lambda v: f"q{int(v)}"}[axis](value)


def parse_value(axis: str, text: str):
    return float(text) if axis == "noise" else int(text)


def level_row_set(axis: str, value) -> dict:
    if axis == "m":
        m = int(value)
        qp, k = m_grid(m)
        return {"name": "no_t0_thin_m",
                "rule": f"M-grid time indices k, 2k, ..., M-1, k = max(1, (M-1)/{THIN}) = {k} "
                        f"({(m - 1) // k} per replicate); M-grid index 0 dropped; declared "
                        "extension of no_t0_thin",
                "slice": {"t": f"t_M[{k}::{k}]", "X": f"X_M[:, {k}::{k}]",
                          "dXdt": f"dXdt_M[:, {k}::{k}]"},
                "full_grid_indices": f"{qp * k}, {2 * qp * k}, ..., {M_C - 1}"}
    return {"name": "no_t0_thin",
            "rule": f"time indices k, 2k, ..., M-1 of every replicate, k = (M-1)/{THIN} = {K_C} "
                    f"({THIN} per replicate); time index 0 and the indices between retained times "
                    "are removed after the estimate",
            "slice": {"t": "t[4::4]", "X": "X[:, 4::4]", "dXdt": "dXdt[:, 4::4]"}}


def level_estimator(axis: str, value) -> dict:
    if axis == "estimator":
        q = int(value)
        return {"id": f"central_h{q}", "family": "central_difference",
                "subfamily": "central_difference", "params": {"h_over_dt": q},
                "module": "srcontrol/perturb_c_level.py (step_operator)",
                "grid": f"the full {M_C}-point grid of the sample's own times; the row-set slice is "
                        "applied to its output",
                "random_component": "none"}
    m = int(value) if axis == "m" else M_C
    return {"id": SPEC["id"], "family": SPEC["family"], "subfamily": SPEC["subfamily"],
            "params": dict(SPEC["params"]), "module": "srcontrol/estimate.py",
            "grid": f"the full {m}-point grid of the sample's own times; the row-set slice is "
                    "applied to its output", "random_component": ESTIMATOR_RANDOMNESS}


def write_level(axis: str, value, level_name: str, command: str, vm: dict, mm: dict,
                hashes: dict) -> Path:
    level_dir = OUT_ROOT / axis / level_name
    if (level_dir / "level.json").exists():
        raise SystemExit(f"{rel(level_dir)}/level.json exists; remove it to regenerate")
    tables = model_index_tables()
    branch = noise_spawn_branch()
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list = [], []
    for seed in ROOT_SEEDS:
        for grp, mids in (("data", MODELS_DATA), ("data-bm", MODELS_BM)):
            out = level_dir / grp / f"s{seed}"
            if (out / "meta.json").exists():
                raise SystemExit(f"{rel(out)}/meta.json exists")
            out.mkdir(parents=True, exist_ok=True)
            ctrl_meta = json.loads((CONTROL_LEVEL / grp / f"s{seed}" / "meta.json").read_text())
            models_meta, per_model = {}, {}
            t_s = None
            for mid in mids:
                a = level_arrays(axis, value, mid, seed, tables, branch)
                t_s = a["t"]
                np.savez(out / f"{mid}.npz", t=a["t"], X=a["X"], dXdt=a["dXdt"],
                         species=np.array(a["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    d_w = np.array(z["dXdt"])
                    check = {"shape": list(z["X"].shape),
                             "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                             "t_identical": bool(np.array_equal(z["t"], a["t"])),
                             "X_identical": bool(np.array_equal(z["X"], a["X"])),
                             "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                             "dXdt_max_abs": float(np.nanmax(np.abs(d_w)))}
                if not (check["t_identical"] and check["X_identical"]):
                    raise SystemExit(f"{rel(out)}/{mid}: write check failed {check}")
                rec = dict(ctrl_meta["models"][mid])
                for k in ("check", "derivation", "replicates_used", "replicate_indices_used",
                          "kept_draw_indices_used"):
                    rec.pop(k, None)
                rec.update(a["dfr"])
                rec["replicates_used"] = int(a["X"].shape[0])
                rec["noise_draw_index_i"] = draw_index(mid, tables)
                rec["derivation"] = a["derivation"]
                rec["level_source"] = a["source"]
                rec["check"] = check
                rec.update(a["extra"])
                models_meta[mid] = rec
                per_model[mid] = {k: a["dfr"][k] for k in ("draws", "failures", "replicates")}
                if seed == ROOT_SEEDS[0]:
                    stratum = tables[0][mid][1] if mid in MODELS_DATA else "BioModels"
                    models_public.append({"model_id": mid, "stratum": stratum,
                                          "dynamic_species": a["species"],
                                          "equations": len(a["species"]), "group": grp})
                    eq_list += [f"{mid}:{s}" for s in a["species"]]
            n_rep = models_meta[mids[0]]["replicates_used"]
            meta = {k: v for k, v in ctrl_meta.items() if k not in ("models", "model_ids",
                                                                    "command", "check")}
            meta.update({
                "command": command, "axis": axis,
                "level_name": level_name, "value": value, "seed": seed, "N": n_rep,
                "M": int(t_s.size),
                "M_source_grid": int(value) if axis == "m" else M_C,
                "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
                "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
                "models_manifest_hash": mm["manifest_hash"],
                "models_manifest_verify_exit_code": mm["exit_code"],
                "row_set": {**level_row_set(axis, value), "times_per_replicate": int(t_s.size),
                            "rows_per_equation": int(n_rep * t_s.size)},
                "estimator": level_estimator(axis, value),
                "control_sample": rel(CONTROL_LEVEL / grp / f"s{seed}"),
                "sha256": hashes, "model_ids": list(mids), "models": models_meta,
            })
            if axis == "noise":
                meta["noise"] = {"sigma": float(value), "spawn_branch": branch,
                                 "spawn_branch_source": "srcontrol/perturb.py NOISE_SPAWN_BRANCH "
                                                        "(read as text via ast)",
                                 "index_rule": "i = data/models.json index; 20 + candidates_gate."
                                               "json order index for BioModels candidates"}
            write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {"path": rel(out), "seed": seed,
                                        "source": models_meta[mids[0]]["level_source"],
                                        "per_model": per_model}
    first = samples["data"]["s80007"]
    n_rep = next(iter(first["per_model"].values()))["replicates"]
    t_per = len(retained_full_indices(axis, value))
    level = {
        "axis": axis, "level_name": level_name,
        "value": value, "control_value": CONTROL_VALUE[axis], "control": rel(CONTROL_LEVEL),
        "P": P_C, "N": n_rep, "M": int(value) if axis == "m" else M_C,
        "row_set": level_row_set(axis, value),
        "times_per_replicate": t_per, "rows_per_equation": n_rep * t_per,
        "estimator": level_estimator(axis, value),
        "model_list": list(MODELS_DATA) + list(MODELS_BM), "models": models_public,
        "equations": len(eq_list), "equation_list": eq_list,
        "root_seeds": list(ROOT_SEEDS),
        "samples": samples["data"],
        "samples_bm": samples["data-bm"],
        "samples_note": ("samples: the data/models.json models (srcontrol.perturb_c_fit, "
                         "srcontrol.perturb_c_target_error --level); samples_bm: BIOMD0000001047, "
                         "BIOMD0000000900 (srcontrol.perturb_c_bm_fit, "
                         "srcontrol.perturb_c_level target-error-bm)"),
        "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "sha256": hashes, "command": command,
    }
    if axis == "noise":
        level["noise_spawn_branch"] = branch
    write_json(level_dir / "level.json", level)
    print(f"wrote {rel(level_dir)}/level.json", flush=True)
    return level_dir


def manifests() -> tuple[dict, dict]:
    vm = verify_manifest()
    mm = verify_models_manifest()
    if vm["exit_code"] != 0 or mm["exit_code"] != 0 or mm["manifest_hash"] != MODELS_MANIFEST_HASH:
        raise SystemExit(f"manifest verification failed: {vm['exit_code']} {mm}")
    return vm, mm


# ---------------------------------------------------------------------------------------------
# Target-error commands
# ---------------------------------------------------------------------------------------------


def target_error_bm(level_dir: Path, command: str) -> Path:
    """<level>/data-bm/target_error.json by srcontrol.perturb_c_bm_control.target_error, unchanged."""
    import srcontrol.perturb_c_bm_control as bmc   # reads deposited_rhs; imported only here
    from srcontrol.perturb_c_target_error import text_report
    vm, mm = manifests()
    hashes = {**script_hashes(), **{f: sha256_file(REPO_ROOT / f) for f in bmc.SCRIPT_FILES}}
    level = json.loads((level_dir / "level.json").read_text())
    gate = json.loads(GATE.read_text())
    cands = [gate["models"][m]["models_json_record"] for m in gate["order"]
             if m in gate["pass"] and m in MODELS_BM]
    samples = {k: {"path": v["path"], "seed": v["seed"]} for k, v in level["samples_bm"].items()}
    te = bmc.target_error({"config_id": CONFIG_ID}, samples, cands, vm, mm, hashes, command)
    te.update({"axis": level["axis"], "level_name": f"{level['level_name']}/data-bm",
               "level_dir": rel(level_dir / "data-bm"), "estimator": level["estimator"]["id"],
               "computed_by": te["computed_by"] + "; srcontrol.perturb_c_bm_control.target_error "
                              "imported unchanged, called by srcontrol.perturb_c_level"})
    out = level_dir / "data-bm" / "target_error.json"
    if not out.resolve().is_relative_to(OUT_ROOT.resolve()):
        raise SystemExit("output must be under runs/perturb-c/")
    write_json(out, te)
    try:
        out.with_suffix(".txt").write_text(text_report(te))
    except (KeyError, TypeError) as exc:
        print(f"text_report skipped ({exc!r})", flush=True)
    print(f"wrote {rel(out)}", flush=True)
    return out


def _rows_by_seed(doc: dict, models) -> dict:
    out = {}
    for s in doc["samples"].values():
        for r in s["equations"]:
            if r["model_id"] in models:
                out[(s["seed"], r["model_id"], r["variable"])] = r
    return out


def check_target_error(level_dir: Path, command: str) -> dict:
    res = {"command": command, "level_dir": rel(level_dir), "files": {}}
    for name, models, lvl, ctl in (
            ("data", MODELS_DATA, level_dir / "target_error.json",
             CONTROL_LEVEL / "target_error.json"),
            ("data-bm", MODELS_BM, level_dir / "data-bm" / "target_error.json",
             CONTROL_LEVEL / "data-bm" / "target_error.json")):
        a = _rows_by_seed(json.loads(lvl.read_text()), set(models))
        b = _rows_by_seed(json.loads(ctl.read_text()), set(models))
        diffs = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                diffs.append({"key": list(key), "missing_in": "level" if key not in a else "control"})
                continue
            for f in sorted(set(a[key]) | set(b[key])):
                if a[key].get(f) != b[key].get(f):
                    diffs.append({"key": list(key), "field": f, "level": a[key].get(f),
                                  "control": b[key].get(f)})
        res["files"][name] = {"level": rel(lvl), "control": rel(ctl),
                              "level_sha256": sha256_file(lvl), "control_sha256": sha256_file(ctl),
                              "pairs_level": len(a), "pairs_control_in_model_set": len(b),
                              "fields_compared": "every key of each (sample, equation) row",
                              "differences": diffs, "identical": not diffs}
    res["identical"] = all(f["identical"] for f in res["files"].values())
    write_json(level_dir / "target_error_check.json", res)
    print(f"target error check {rel(level_dir)}: identical {res['identical']} "
          f"(data {res['files']['data']['pairs_level']} pairs, data-bm "
          f"{res['files']['data-bm']['pairs_level']} pairs)", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_level")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--axis", choices=AXES, required=True)
    w.add_argument("--value", required=True)
    w.add_argument("--level-name", default=None)
    b = sub.add_parser("target-error-bm")
    b.add_argument("--level", required=True)
    c = sub.add_parser("check-target-error")
    c.add_argument("--level", required=True)
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_level"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "write":
        value = parse_value(args.axis, args.value)
        vm, mm = manifests()
        write_level(args.axis, value, args.level_name or default_level_name(args.axis, value),
                    command, vm, mm, script_hashes())
    elif args.cmd == "target-error-bm":
        target_error_bm((REPO_ROOT / args.level).resolve(), command)
    elif args.cmd == "check-target-error":
        check_target_error((REPO_ROOT / args.level).resolve(), command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
