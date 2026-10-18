"""perturb-e axes n, m, noise and estimator on the adopted control fd8-m201: non-integrating level
generator and data-only pilots.

    .venv/bin/python -m srcontrol.perturb_e_axes write --axis <n|m|noise|estimator> --value <v> \\
        [--level-name <name>]
        # writes runs/perturb-e/axes/<axis>/<level>/{data,data-bm}/s<seed>/<model>.npz + meta.json
        # and <level>/level.json in the fd8-m201 layout; refuses unless
        # runs/perturb-e/axes/<axis>/ladder.json exists (a ladder is declared before
        # any level of its axis exists)
    .venv/bin/python -m srcontrol.perturb_e_axes pilot [--axis <axis>]
        # data-only pilot in memory; writes runs/perturb-e/axes/<axis>/pilot/pilot.json and pilot.md

Control (adopted fd8-m201; runs/perturb-e/control/adopted.json is not read by this module):
runs/perturb-e/control/fd8-m201/{data,data-bm}/s<seed>/<model>.npz holds the 199 times t_2, ..., t_200
of the 201-point grid t_k = k stop/200 (full-grid indices 16, 24, ..., 1600 of
numpy.linspace(0, stop, 1601)), N_c = 20 kept replicates, P_c = 25, and dXdt = the order-8 finite
difference on the sample's own 201 times (srcontrol.perturb_e_m201.fd_target_m(
srcontrol.perturb_e_pilot.fd_operator_u(8, 201), t_201, X_201), 9-point stencils of consecutive sample
times, centered where they fit and otherwise shifted inside, Fornberg weights), rows t_2..t_200. The
stored arrays omit t_0 and t_1. This module reads all 201 times from the control's generator source
runs/perturb-e/control/m201/source/s<seed>/<model>.npz (t (201,), X (20, 201, S), kept_draw_indices;
the arrays the control was written from; no integration). Control checks per (seed, model), recorded
and required by the pilot: source t = numpy.linspace(0, stop, 1601)[0::8]; source t[2:], X[:, 2:],
species and kept_draw_indices equal the control's stored t, X, species and meta.json kept indices; and
fd_target_m on the source reproduces the stored dXdt (numpy.array_equal). Draw-stream check
(recorded): X(t_0) = sbml_initial_values (1 + u_j) for each kept draw j, u = rng.uniform(-0.25, 0.25,
size=S) per draw from default_rng(SeedSequence(seed).spawn(20 | 27)[child]) in draw order.

Levels (each changes exactly one property of fd8-m201):

  n          first N of the 20 kept replicates; the order-8 target on the 201 times computed per
             replicate as at the control; rows t_2..t_200 (199 N rows per equation).
  m          M uniform times on [0, stop] forming an exact subset of the control's 201 times,
             (M - 1) | 200: control-grid indices 0, q', 2q', ..., 200, q' = 200 / (M - 1); the order-8
             target on the level's own M times by the control's stencil rule (fd_operator_u(8, M));
             rows t_2..t_(M-1) of the M-grid (20 (M - 2) rows per equation). M_min = the smallest M at
             which the 9-point stencil is defined (fd_operator_u(8, M) needs M >= 9).
  noise      X_sigma = X (1 + sigma e) at all 201 times, e = default_rng(SeedSequence(entropy=seed,
             spawn_key=(NOISE_SPAWN_BRANCH, i))).standard_normal((20, 201, S)) (perturb-d's noise-axis
             seeding; one realization per sample, shared by its restarts); NOISE_SPAWN_BRANCH read from
             srcontrol/perturb.py as text; i = data/models.json index, or 20 + the candidates_gate.json
             order index for a BioModels model; the order-8 target re-estimated from the noisy 201-time
             array; rows t_2..t_200; stored X is the noisy slice.
  estimator  integer q: the order-8 target at step q h_c (h_c = stop/200) on the control's 201 times:
             at each t_k the 9-point stencil t_a, t_(a+q), ..., t_(a+8q), a = min(max(k - 4q, 0),
             200 - 8q) (centered on t_k where it fits inside t_0..t_200, otherwise shifted to the
             nearest position inside), Fornberg weights exact for polynomials of degree <= 8 evaluated
             at t_k (step_operator_u); rows t_2..t_200. q_max = the largest q with 8q <= 200 (25).
             q = 1 equals fd_operator_u(8, 201) (numpy.array_equal, asserted).

Every estimator forms its target from the level's own times only. The pilots are
data-only: no deposited_rhs, target error e, L_dep, threshold or recovery count is read or
computed; data/models.json is read for model_id, stratum and index only (and, by the write command's
selection check, for equation variable names), candidates_gate.json for its 'order' list only; every
file opened during a command is recorded and the pilot refuses if a target-error, threshold, score, fit,
V5lex, summary or adoption file was opened. Imports neither pysr nor roadrunner (asserted).

Provenance: data/verify_manifest.py and runs/perturb-c/models/ manifest hashes in every stored file;
root seeds, draw-stream child per model, kept draw indices and every noise seed; script sha256 in every
stored file.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_c_level as lv              # imported unchanged
import srcontrol.perturb_c_level_pilot as lp        # imported unchanged
import srcontrol.perturb_d_screen as ps             # imported unchanged
import srcontrol.perturb_e_control as pc            # imported unchanged
import srcontrol.perturb_e_pilot as pp              # imported unchanged
import srcontrol.perturb_e_m201 as m2               # imported unchanged
from srcontrol.estimate import _block, _unblock, unit_times
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

MODULE = "srcontrol/perturb_e_axes.py"
REPO_ROOT = ps.REPO_ROOT
RUNS_E = pc.RUNS_E
AXES_ROOT = RUNS_E / "axes"
CONTROL = pc.CONTROL / "fd8-m201"
SOURCE = m2.SOURCE                                   # runs/perturb-e/control/m201/source
ROOT_SEEDS = tuple(pc.ROOT_SEEDS)
MODELS_DATA, MODELS_BM = tuple(lv.MODELS_DATA), tuple(lv.MODELS_BM)
ALL_MODELS = MODELS_DATA + MODELS_BM
AXES = ("n", "m", "noise", "estimator")
N_C, M_C, P_C, ORDER = 20, 201, 25.0, 8
HALF = ORDER // 2
FIRST = 2                                            # first retained grid index (t_2)
LAST = M_C - 1                                       # 200
M_FULL = 1601
FULL_STRIDE = 8                                      # control times at full-grid indices 0, 8, ..., 1600
T_PER_C = M_C - FIRST                                # 199
CONTROL_VALUE = {"n": 20, "m": 201, "noise": 0.0, "estimator": 1}
CANDIDATES = {
    "n": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15],
    "m": [3, 5, 6, 9, 11, 21, 26, 41, 51, 101],
    "noise": [2.0 ** -k for k in range(1, 15)],
    "estimator": [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25],
}
POLY_TOL = 1e-9
RESERVED_NAMES = ("pilot",)
FORBIDDEN_READS = ("target_error", "thresholds.json", "adopted.json", "summary.json", "/fits",
                   "/score", "v5lex", "pooled_score", "hall_of_fame", "/hof/", "run_meta.json")
SCRIPT_FILES = {
    MODULE: "this module",
    "srcontrol/perturb_e_m201.py": ("generator of the control samples (adopted control fd8-m201); "
                                    "imported unchanged: fd_target_m, stencil_rule, "
                                    "estimator_record, SOURCE"),
    "srcontrol/perturb_e_pilot.py": "imported unchanged: fornberg_weights, fd_operator_u",
    "srcontrol/perturb_e_control.py": ("imported unchanged: RUNS_E, CONTROL, ROOT_SEEDS, "
                                       "selection_check (write command)"),
    "srcontrol/perturb_d_screen.py": ("imported unchanged: manifests, provenance_record, cmp_arrays, "
                                      "sha256_file, rel, SEED_DERIVATION"),
    "srcontrol/perturb_c_level.py": ("imported unchanged: draw_index, noise_seed, noise_spawn_branch, "
                                     "model_index_tables, group, load_npz, MODELS_DATA, MODELS_BM"),
    "srcontrol/perturb_c_level_pilot.py": "imported unchanged: design, quart, summarize, table",
    "srcontrol/perturb_c_level_int.py": ("check_manifests (via perturb_d_screen.manifests); "
                                         "integrate is not called"),
    "srcontrol/estimate.py": "_block, _unblock, unit_times (via fd_target_m)",
    "srcontrol/perturb.py": "NOISE_SPAWN_BRANCH, read as text",
    "srcontrol/perturb_c_synth.py": "draw stream definition (perturb-c), not called",
    "srcontrol/perturb_c_bm_synth.py": "draw stream definition (BioModels, perturb-c), not called",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest check",
    "srcontrol/gap_report.py": "data/verify_manifest.py wrapper",
    "srcontrol/score.py": "_clean (json cleaning)",
    "srcontrol/recovery.py": "MODELS_PATH, REPO_ROOT",
    "srcontrol/perturb_c_fit.py": "selected_pairs (write command's selection check); no fit",
    "srcontrol/perturb_c_bm_fit.py": "selected_pairs (write command's selection check); no fit",
    "srcontrol/fit.py": "select_equations (via selected_pairs); no fit, no pysr import",
}


# ---------------------------------------------------------------------------------------------
# Helpers, file audit, script sha256
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    return lv.rel(p)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


_AUDIT = {"on": False, "paths": set()}
_ROOT_STR = str(REPO_ROOT.resolve())


def _audit_hook(event: str, args) -> None:
    if event != "open" or not _AUDIT["on"] or not args:
        return
    p = args[0]
    if not isinstance(p, (str, bytes, os.PathLike)):
        return
    try:
        s = os.path.abspath(os.fsdecode(p))
    except Exception:                  # noqa: BLE001 - audit must not raise
        return
    if s.startswith(_ROOT_STR + os.sep) and not s.endswith((".py", ".pyc", ".so")):
        _AUDIT["paths"].add(s[len(_ROOT_STR) + 1:])


sys.addaudithook(_audit_hook)


def audit_record() -> dict:
    paths = sorted(_AUDIT["paths"])
    bad = [p for p in paths if any(f in p for f in FORBIDDEN_READS)]
    return {"rule": ("every file under the repository opened by this process after the "
                     "data-provenance manifest checks (sys.addaudithook 'open' events; .py/.pyc "
                     f"excluded); refused patterns {list(FORBIDDEN_READS)}"),
            "files_opened": paths, "count": len(paths), "forbidden_opened": bad,
            "data_models_json_use": ("model_id, stratum and index (srcontrol.perturb_c_level."
                                     "model_index_tables); write command only: equation variable "
                                     "names (selection check)"),
            "candidates_gate_json_use": "'order' list only"}


def operator_functions() -> dict:
    return {"srcontrol.perturb_e_pilot.fornberg_weights": pp.fornberg_weights,
            "srcontrol.perturb_e_pilot.stencil_start": pp.stencil_start,
            "srcontrol.perturb_e_pilot.fd_operator_u": pp.fd_operator_u,
            "srcontrol.perturb_e_m201.fd_target_m": m2.fd_target_m,
            "srcontrol.estimate.unit_times": unit_times,
            "srcontrol.estimate._block": _block, "srcontrol.estimate._unblock": _unblock}


def operator_code_hashes() -> dict:
    return {k: sha256_text(inspect.getsource(f)) for k, f in operator_functions().items()}


def script_sha256_map() -> dict:
    out = {f: ps.sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out.setdefault(rel(Path(f)), ps.sha256_file(Path(f)))
    return out


# ---------------------------------------------------------------------------------------------
# Operators (sample's own times only; no deposited equation)
# ---------------------------------------------------------------------------------------------


_OPS: dict = {}


def fd8_operator(m: int) -> np.ndarray:
    """The control estimator on m uniform times: srcontrol.perturb_e_pilot.fd_operator_u(8, m)."""
    key = ("fd8", m)
    if key not in _OPS:
        _OPS[key] = pp.fd_operator_u(ORDER, m)[0]
    return _OPS[key]


def step_start(k: int, q: int, m: int = M_C, p: int = ORDER) -> int:
    """a = min(max(k - (p/2) q, 0), (m - 1) - p q): first grid index of row k's stencil."""
    return min(max(k - (p // 2) * q, 0), (m - 1) - p * q)


def step_operator_u(q: int, m: int = M_C, p: int = ORDER) -> tuple[np.ndarray, list[int]]:
    """(D, starts): the order-p first-derivative operator in u = t/stop units on m uniform times at
    step q: row k uses the nodes t_a, t_(a+q), ..., t_(a+pq), a = step_start(k, q), with Fornberg
    weights (srcontrol.perturb_e_pilot.fornberg_weights) on the node offsets 0, q, ..., pq in units
    of h_c evaluated at k - a, divided by du = 1/(m - 1). q = 1 is fd_operator_u(p, m)."""
    q = int(q)
    if q < 1 or p * q > m - 1:
        raise ValueError(f"q = {q}: need 1 <= q and {p} q <= {m - 1}")
    key = ("step", q, m, p)
    if key in _OPS:
        return _OPS[key]
    du = 1.0 / (m - 1)
    nodes = q * np.arange(p + 1, dtype=np.float64)
    cols = q * np.arange(p + 1)
    d = np.zeros((m, m), dtype=np.float64)
    starts = []
    for k in range(m):
        a = step_start(k, q, m, p)
        w = pp.fornberg_weights(float(k - a), nodes, 1)[:, 1]
        d[k, a + cols] = w / du
        starts.append(a)
    _OPS[key] = (d, starts)
    return _OPS[key]


def poly_check(d_u: np.ndarray, p: int = ORDER) -> dict:
    """Exactness of d_u (u units) on s^k, k = 0..p, s = linspace(0, 1, m): max over k of
    max|d_u s^k - k s^(k-1)| / max|k s^(k-1)| (k = 0: bound scale 1)."""
    m = d_u.shape[0]
    s = np.linspace(0.0, 1.0, m)
    worst = 0.0
    for k in range(p + 1):
        got = d_u @ (s ** k)
        exact = k * s ** (k - 1) if k >= 1 else np.zeros_like(s)
        scale = float(np.max(np.abs(exact))) if k >= 1 else 1.0
        worst = max(worst, float(np.max(np.abs(got - exact))) / scale)
    return {"max_dev_over_scale": worst, "tolerance": POLY_TOL, "pass": bool(worst <= POLY_TOL)}


def estimator_stencil_rule(q: int) -> str:
    lo, hi = HALF * q, LAST - HALF * q
    return (f"at each t_k the 9-point stencil of sample times spaced {q} h_c, t_a, t_(a+{q}), ..., "
            f"t_(a+{ORDER * q}), a = min(max(k - {HALF * q}, 0), {LAST - ORDER * q}): centered on "
            f"t_k for k = {lo}, ..., {hi} and shifted to the nearest position inside t_0, ..., "
            f"t_{LAST} at the ends (k < {lo}: a = 0; k > {hi}: a = {LAST - ORDER * q}); Fornberg "
            f"weights exact for polynomials of degree <= {ORDER} evaluated at t_k (t_k is a "
            f"stencil node where (k - a) is a multiple of {q}); h_c = stop/{LAST}")


def m_stride(m: int) -> int:
    """q' = 200 / (M - 1) for an M-grid that is an exact subset of the control's 201 times and on
    which the control estimator is defined."""
    m = int(m)
    if m < 2 or LAST % (m - 1):
        raise ValueError(f"M = {m}: (M - 1) does not divide {LAST}")
    if ORDER > m - 1:
        raise ValueError(f"M = {m}: the {ORDER + 1}-point stencil needs M >= {ORDER + 1}")
    return LAST // (m - 1)


def retained_idx(axis: str, value) -> np.ndarray:
    """Control-grid (0..200) indices of the level's retained times."""
    if axis == "m":
        return np.arange(0, M_C, m_stride(int(value)))[FIRST:]
    return np.arange(FIRST, M_C)


# ---------------------------------------------------------------------------------------------
# Control arrays (from the control's generator source, no integration)
# ---------------------------------------------------------------------------------------------


class Control:
    """Per (seed, model): 201-time t and X (20, 201, S) from the m201 source, the stored control
    arrays (rows t_2..t_200), records and checks."""

    def __init__(self):
        self.tables = lv.model_index_tables()
        self.branch = lv.noise_spawn_branch()
        self.meta, self.src_meta, self.data = {}, {}, {}
        for seed in ROOT_SEEDS:
            self.src_meta[seed] = json.loads((SOURCE / f"s{seed}" / "meta.json").read_text())
            for grp in ("data", "data-bm"):
                self.meta[(seed, grp)] = json.loads(
                    (CONTROL / grp / f"s{seed}" / "meta.json").read_text())
            for mid in ALL_MODELS:
                self.data[(seed, mid)] = self._load(seed, mid)
        self.level_json_sha256 = sha(CONTROL / "level.json")
        self.meta_sha256 = {f"{grp}/s{seed}": sha(CONTROL / grp / f"s{seed}" / "meta.json")
                            for seed in ROOT_SEEDS for grp in ("data", "data-bm")}
        self.source_meta_sha256 = {f"s{seed}": sha(SOURCE / f"s{seed}" / "meta.json")
                                   for seed in ROOT_SEEDS}

    def stream(self, mid: str) -> tuple[int, int]:
        """(spawn count, child index) of the draw stream of a model."""
        i = lv.draw_index(mid, self.tables)
        return (20, i) if mid in MODELS_DATA else (27, i)

    def _load(self, seed: int, mid: str) -> dict:
        grp = lv.group(mid)
        d = CONTROL / grp / f"s{seed}"
        rec = self.meta[(seed, grp)]["models"][mid]
        arr = lv.load_npz(d / f"{mid}.npz")
        sd = SOURCE / f"s{seed}"
        srec = self.src_meta[seed]["models"][mid]
        with np.load(sd / f"{mid}.npz") as z:
            t = np.asarray(z["t"], dtype=float)
            x = np.asarray(z["X"], dtype=float)
            species = [str(s) for s in z["species"]]
            kept = [int(k) for k in z["kept_draw_indices"]]
        stop = float(rec["stop"])
        y = m2.fd_target_m(fd8_operator(M_C), t, x) if x.shape[1] == M_C else None
        chk = {
            "source_path_equal_meta": rec.get("source_sample") == rel(sd),
            "shapes": {"source_X": list(x.shape), "control_X": list(arr["X"].shape),
                       "control_dXdt": list(arr["dXdt"].shape)},
            "N_20": x.shape[0] == N_C and arr["X"].shape[0] == N_C and len(kept) == N_C,
            "t_equal_linspace_0_8_1600": bool(np.array_equal(
                t, np.linspace(0.0, stop, M_FULL)[0::FULL_STRIDE])),
            "t_2_200_equal_control": bool(np.array_equal(t[FIRST:], arr["t"])),
            "X_2_200_equal_control": bool(x.shape[1] == M_C
                                          and np.array_equal(x[:, FIRST:, :], arr["X"])),
            "species_equal_control": species == arr["species"],
            "kept_equal_control_meta": kept == list(rec["kept_draw_indices"]),
            "kept_equal_source_meta": kept == list(srec["kept_draw_indices"]),
            "target_equal_control": bool(y is not None and np.array_equal(y, arr["dXdt"])),
        }
        chk["pass"] = all(v for k, v in chk.items() if k != "shapes")
        spawn, child_i = self.stream(mid)
        ds = rec["draw_stream"]
        child = np.random.SeedSequence(seed).spawn(spawn)[child_i]
        s = x.shape[2]
        u = np.random.default_rng(child).uniform(-P_C / 100.0, P_C / 100.0,
                                                 size=(max(kept) + 1, s))
        x0 = np.array(rec["sbml_initial_values"], dtype=float) * (1.0 + u[kept])
        with np.errstate(divide="ignore", invalid="ignore"):
            rdiff = np.abs(x0 - x[:, 0, :]) / np.where(np.abs(x0) > 0, np.abs(x0), 1.0)
        draw_check = {"stream_equal_meta": (ds["spawn_count"], ds["child_index"]) == (spawn, child_i),
                      "x0_array_equal": bool(np.array_equal(x0, x[:, 0, :])),
                      "x0_max_rel_diff": float(np.max(rdiff))}
        return {"t": t, "X": x, "dXdt": arr["dXdt"], "species": species, "record": rec,
                "source_record": srec, "kept": kept, "stop": stop, "stored_t": arr["t"],
                "stored_X": arr["X"], "path": rel(d), "source_path": rel(sd), "check": chk,
                "draw_check": draw_check,
                "child": {"root_seed": seed, "spawn_count": spawn, "child_index": child_i,
                          "entropy": child.entropy, "spawn_key": list(child.spawn_key),
                          "bit_generator": "PCG64"}}

    def checks_summary(self) -> dict:
        rows = [{"seed": k[0], "model_id": k[1], **v["check"], "draw_stream": v["draw_check"]}
                for k, v in self.data.items()]
        keys = [k for k in rows[0] if k not in ("seed", "model_id", "shapes", "draw_stream")]
        return {"rule": ("per (seed, model): runs/perturb-e/control/m201/source/s<seed> t = "
                         "linspace(0, stop, 1601)[0::8]; its t[2:], X[:, 2:], species and "
                         "kept_draw_indices equal the control's stored npz and meta.json; "
                         "fd_target_m(fd_operator_u(8, 201), t, X) equals the stored dXdt "
                         "(numpy.array_equal); draw stream: X(t_0) against sbml_initial_values "
                         "(1 + u_kept) (recorded, not part of pass)"),
                "pairs": len(rows), "pass": sum(r["pass"] for r in rows),
                "all_pass": all(r["pass"] for r in rows),
                "counts": {k: sum(bool(r[k]) for r in rows) for k in keys},
                "draw_stream_x0_array_equal": sum(r["draw_stream"]["x0_array_equal"] for r in rows),
                "draw_stream_child_equal_meta": sum(r["draw_stream"]["stream_equal_meta"]
                                                    for r in rows),
                "draw_stream_x0_max_rel_diff": max(r["draw_stream"]["x0_max_rel_diff"]
                                                   for r in rows),
                "failed": [f"{r['seed']}:{r['model_id']}" for r in rows if not r["pass"]],
                "control_level_json_sha256": self.level_json_sha256,
                "control_meta_sha256": self.meta_sha256,
                "source_meta_sha256": self.source_meta_sha256}


# ---------------------------------------------------------------------------------------------
# Level arrays
# ---------------------------------------------------------------------------------------------


def level_arrays(ctl: Control, axis: str, value, mid: str, seed: int) -> dict:
    c = ctl.data[(seed, mid)]
    t, x, rec = c["t"], c["X"], c["record"]
    kept = list(c["kept"])
    out = {"species": c["species"], "extra": {}, "record": rec, "kept": kept, "grid_M": M_C,
           "dfr": {"draws": rec["draws"], "failures": rec["failures"], "replicates": N_C,
                   "failed_draw_indices": list(rec["failed_draw_indices"])}}
    if axis == "n":
        n = int(value)
        if not 1 <= n <= N_C or n != value:
            raise ValueError(f"N = {value} outside the integers in [1, {N_C}]")
        y = m2.fd_target_m(fd8_operator(M_C), t, x[:n])
        out.update(t=t[FIRST:], X=x[:n, FIRST:, :], dXdt=y, kept=kept[:n])
        draws = kept[n - 1] + 1
        out["dfr"] = {"draws": draws, "failures": draws - n, "replicates": n,
                      "failed_draw_indices": [f for f in rec["failed_draw_indices"] if f < draws]}
        out["derivation"] = (f"first {n} of the control's 20 kept replicates; order-8 finite "
                             "difference (fd_target_m(fd_operator_u(8, 201))) on the 201 times per "
                             "replicate; rows t_2..t_200")
    elif axis == "m":
        m = int(value)
        if m != value:
            raise ValueError("M must be an integer")
        qp = m_stride(m)
        idx = np.arange(0, M_C, qp)
        t_m, x_m = t[idx], x[:, idx, :]
        y = m2.fd_target_m(fd8_operator(m), t_m, x_m)
        out.update(t=t_m[FIRST:], X=x_m[:, FIRST:, :], dXdt=y, grid_M=m)
        out["extra"].update(control_grid_stride=qp, full_grid_stride=FULL_STRIDE * qp)
        out["derivation"] = (f"states at control-grid indices 0, {qp}, ..., {LAST} ({m} times; "
                             f"full-grid indices 0, {FULL_STRIDE * qp}, ..., {M_FULL - 1}); "
                             f"order-8 finite difference (fd_target_m(fd_operator_u(8, {m}))) on "
                             f"that {m}-point grid; rows t_2..t_{m - 1} of the {m}-grid")
    elif axis == "noise":
        sigma = float(value)
        if not sigma >= 0:
            raise ValueError("sigma < 0")
        i = lv.draw_index(mid, ctl.tables)
        ss = lv.noise_seed(seed, i, ctl.branch)
        e = np.random.default_rng(ss).standard_normal(x.shape)
        xn = x * (1.0 + sigma * e)
        y = m2.fd_target_m(fd8_operator(M_C), t, xn)
        out.update(t=t[FIRST:], X=xn[:, FIRST:, :], dXdt=y)
        out["extra"]["noise_seed"] = {
            "entropy": ss.entropy, "spawn_key": list(ss.spawn_key), "bit_generator": "PCG64",
            "draw": "default_rng(SeedSequence(entropy, spawn_key)).standard_normal(X.shape)",
            "X_shape": list(x.shape), "index_i": i}
        out["extra"]["sign_flipped_entries_201_grid"] = int(np.sum(1.0 + sigma * e <= 0))
        out["derivation"] = (f"X (1 + {sigma!r} e) at the 201 times; order-8 finite difference "
                             "(fd_target_m(fd_operator_u(8, 201))) on the noisy 201-point array; "
                             "rows t_2..t_200; stored X is the noisy slice")
    elif axis == "estimator":
        q = int(value)
        if q != value:
            raise ValueError("q must be an integer")
        d_u, starts = step_operator_u(q)
        y = m2.fd_target_m(d_u, t, x)
        out.update(t=t[FIRST:], X=x[:, FIRST:, :], dXdt=y)
        off = [k for k in range(M_C) if (k - starts[k]) % q]
        out["extra"]["rows_off_node_201"] = len(off)
        out["extra"]["retained_rows_off_node"] = sum(1 for k in off if k >= FIRST)
        out["derivation"] = (f"order-8 finite difference at step {q} h_c on the 201 times "
                             f"(srcontrol.perturb_e_axes.step_operator_u({q}), stencils shifted "
                             "inside at the ends, Fornberg weights evaluated at t_k); rows "
                             "t_2..t_200")
    else:
        raise ValueError(axis)
    return out


def level_name(axis: str, value) -> str:
    return {"n": lambda v: f"n{int(v)}", "m": lambda v: f"m{int(v)}",
            "noise": lambda v: f"sigma{float(v):.6g}", "estimator": lambda v: f"q{int(v)}"}[axis](value)


def parse_value(axis: str, text: str):
    return float(text) if axis == "noise" else int(text)


def level_estimator(axis: str, value) -> dict:
    if axis == "estimator":
        q = int(value)
        return {"id": f"fd8-q{q}", "family": "finite_difference", "order": ORDER, "step_q": q,
                "stencil_rule": estimator_stencil_rule(q),
                "implementation": (f"srcontrol.perturb_e_m201.fd_target_m(srcontrol.perturb_e_axes."
                                   f"step_operator_u({q}), t_201, X_201): Fornberg weights "
                                   "(srcontrol.perturb_e_pilot.fornberg_weights, numpy float64) on "
                                   f"the node offsets 0, {q}, ..., {ORDER * q} in units of h_c "
                                   "evaluated at k - a, divided by du = 1/200; (D_u @ block(X_201)) "
                                   "/ stop; rows t_2..t_200 kept"),
                "module": MODULE,
                "grid": ("the 201-point full-window grid of the sample's own times (full-grid "
                         "indices 0, 8, ..., 1600); the row-set slice t_2..t_200 is applied to its "
                         "output"),
                "random_component": "none: fixed finite-difference weights; deterministic"}
    if axis == "m":
        m = int(value)
        qp = m_stride(m)
        return {"id": "fd8", "family": "finite_difference", "order": ORDER,
                "stencil_rule": m2.stencil_rule(ORDER, m),
                "implementation": (f"srcontrol.perturb_e_m201.fd_target_m(srcontrol.perturb_e_pilot."
                                   f"fd_operator_u(8, {m}), t_{m}, X_{m}): the control's estimator "
                                   f"on the level's own {m} times, du = 1/{m - 1}; rows "
                                   f"t_2..t_{m - 1} kept"),
                "module": "srcontrol/perturb_e_m201.py",
                "grid": (f"the {m}-point grid of the level's own times (control-grid indices 0, "
                         f"{qp}, ..., {LAST}; full-grid indices 0, {FULL_STRIDE * qp}, ..., "
                         f"{M_FULL - 1}); the row-set slice t_2..t_{m - 1} is applied to its output"),
                "random_component": "none: fixed finite-difference weights; deterministic"}
    return m2.estimator_record(ORDER)


def level_grid(axis: str, value) -> int:
    return int(value) if axis == "m" else M_C


def row_set(axis: str, value) -> dict:
    m = level_grid(axis, value)
    ridx = retained_idx(axis, value)
    return {"name": "full_no_t0_t1",
            "rule": (f"{m}-point grid time indices 2, ..., {m - 1} (t_0 and t_1 of the level's "
                     f"grid dropped, as at the control); stencils on all {m} times"),
            "slice": {"t": f"t_{m}[2:]", "X": f"X_{m}[:, 2:]", "dXdt": f"dXdt_{m}[:, 2:]"},
            "control_grid_indices": [int(i) for i in ridx],
            "full_grid_indices": [int(FULL_STRIDE * i) for i in ridx],
            "times_per_replicate": int(ridx.size)}


# ---------------------------------------------------------------------------------------------
# Level writing (fd8-m201 layout)
# ---------------------------------------------------------------------------------------------


def model_record(ctl: Control, a: dict, mid: str, seed: int, check: dict) -> dict:
    c = ctl.data[(seed, mid)]
    r = copy.deepcopy(c["record"])
    d = a["dfr"]
    r.update({"draws": d["draws"], "failures": d["failures"], "replicates": d["replicates"],
              "failed_draw_indices": d["failed_draw_indices"], "kept_draw_indices": a["kept"],
              "replicates_used": int(a["X"].shape[0]), "check": check,
              "derivation": a["derivation"], "control_sample": c["path"],
              "draw_stream_child": c["child"]})
    if d["failures"] != c["record"]["failures"]:
        r["failures_integrated_at_level"] = d["failures"]
        r["failure_reasons"] = {
            "control_failure_reasons": c["record"]["failure_reasons"],
            "note": ("per-draw reasons are not itemized in the control record; this level's failed "
                     "draws are failed_draw_indices (the control's failed draws below draws)")}
    r.update(a["extra"])
    return r


def write_level(ctl: Control, axis: str, value, name: str, command: str, vm: dict, mm: dict,
                hashes: dict, extra_level: dict | None = None) -> Path:
    t_start = time.time()
    level_dir = AXES_ROOT / axis / name
    if level_dir.exists() and any(level_dir.iterdir()):
        raise SystemExit(f"{rel(level_dir)} exists and is not empty; not overwritten")
    data_provenance = ps.provenance_record(vm, mm)
    est = level_estimator(axis, value)
    m_grid = level_grid(axis, value)
    rs = row_set(axis, value)
    t_per = rs["times_per_replicate"]
    samples = {"data": {}, "data-bm": {}}
    eq_list, kept_all, failures, noise_seeds = [], {}, [], {}
    for seed in ROOT_SEEDS:
        kept_all[f"s{seed}"] = {}
        for grp, mids in (("data", MODELS_DATA), ("data-bm", MODELS_BM)):
            out = level_dir / grp / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            models_meta, per_model, n_rep = {}, {}, None
            for mid in mids:
                a = level_arrays(ctl, axis, value, mid, seed)
                n_rep = int(a["X"].shape[0])
                np.savez(out / f"{mid}.npz", t=a["t"], X=a["X"], dXdt=a["dXdt"],
                         species=np.array(a["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    tw, xw, dw = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
                    spw = [str(s) for s in z["species"]]
                check = {"shape": list(xw.shape),
                         "rows_per_equation": int(xw.shape[0] * xw.shape[1]),
                         "t_identical": bool(np.array_equal(tw, a["t"])),
                         "X_identical": bool(np.array_equal(xw, a["X"])),
                         "dXdt_identical": bool(np.array_equal(dw, a["dXdt"])),
                         "species_identical": spw == a["species"],
                         "t_equals_control_grid_retained": bool(np.array_equal(
                             tw, ctl.data[(seed, mid)]["t"][retained_idx(axis, value)])),
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(dw))),
                         "dXdt_max_abs": float(np.nanmax(np.abs(dw)))}
                if not (all(check[k] for k in ("t_identical", "X_identical", "dXdt_identical",
                                               "species_identical",
                                               "t_equals_control_grid_retained"))
                        and check["shape"] == [n_rep, t_per, len(a["species"])]):
                    raise SystemExit(f"{rel(out)}/{mid}: write check failed {check}")
                models_meta[mid] = model_record(ctl, a, mid, seed, check)
                per_model[mid] = {**{k: a["dfr"][k] for k in ("draws", "failures", "replicates",
                                                               "failed_draw_indices")},
                                  "kept_draw_indices": a["kept"]}
                kept_all[f"s{seed}"][mid] = a["kept"]
                if a["dfr"]["failures"]:
                    failures.append({"seed": seed, "model_id": mid, "draws": a["dfr"]["draws"],
                                     "failures": a["dfr"]["failures"],
                                     "replicates": a["dfr"]["replicates"],
                                     "failed_draw_indices": a["dfr"]["failed_draw_indices"]})
                if "noise_seed" in a["extra"]:
                    noise_seeds[f"{seed}:{mid}"] = a["extra"]["noise_seed"]
                if seed == ROOT_SEEDS[0]:
                    eq_list += [f"{mid}:{s}" for s in a["species"]]
            cmeta = ctl.meta[(seed, grp)]
            meta = copy.deepcopy(cmeta)
            meta.update({
                "command": command, "seed": seed, "P": P_C,
                "N": n_rep, "M": t_per, "M_source_grid": m_grid, "d": 1, "scale": 1.0,
                **data_provenance,
                "config_id": name,
                "window": {"rule": (f"full simulation period [0, stop]; the {m_grid} times "
                                    f"t_k = k stop/{m_grid - 1} at full-grid indices 0, "
                                    f"{FULL_STRIDE * LAST // (m_grid - 1)}, ..., {M_FULL - 1} of "
                                    f"numpy.linspace(0, stop, {M_FULL})"),
                           "full_grid_indices": (f"0, {FULL_STRIDE * LAST // (m_grid - 1)}, ..., "
                                                 f"{M_FULL - 1}")},
                "row_set": rs,
                "estimator": {**est, "call": est["implementation"].split(":")[0]},
                "numpy_version": np.__version__,
                "protocol": {**cmeta["protocol"],
                             "replicates": (f"the first {n_rep} of the control's 20 kept replicates"
                                            if axis == "n" else cmeta["protocol"]["replicates"]),
                             "times": (f"numpy.linspace(0, stop, {M_FULL}) at indices 0, "
                                       f"{FULL_STRIDE * LAST // (m_grid - 1)}, ..., {M_FULL - 1}"),
                             "targets": (f"{est['id']} estimate from the level's own {m_grid} times "
                                         "only, rows t_2.. retained; roadrunner rates not computed; "
                                         "the 1601-time states are not used"),
                             "level_rule": a_rule(axis, value)},
                "sha256": hashes,
                "npz_fields": {"t": f"({t_per},)", "X": f"(R, {t_per}, S)",
                               "dXdt": f"(R, {t_per}, S)", "species": "(S,)"},
                "axis": axis, "level_name": name, "value": value,
                "reference_control_sample": rel(CONTROL / grp / f"s{seed}"),
                "reference_note": (f"adopted control fd8-m201; this level changes only the {axis} "
                                   "property"),
                "models": models_meta})
            meta["control_meta_sha256"] = ctl.meta_sha256[f"{grp}/s{seed}"]
            if axis == "noise":
                meta["noise"] = {"sigma": float(value), "spawn_branch": ctl.branch,
                                 "spawn_branch_source": "srcontrol/perturb.py NOISE_SPAWN_BRANCH "
                                                        "(read as text via ast)",
                                 "index_rule": "i = data/models.json index; 20 + candidates_gate."
                                               "json order index for BioModels"}
            write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {
                "path": rel(out), "seed": seed, "source": ctl.data[(seed, mids[0])]["source_path"],
                "control_sample": rel(CONTROL / grp / f"s{seed}"), "per_model": per_model}
    sel = pc.selection_check(level_dir, eq_list)
    if not sel["ok"]:
        raise SystemExit(f"{rel(level_dir)}: selection check failed")
    clevel = json.loads((CONTROL / "level.json").read_text())
    level = copy.deepcopy(clevel)
    n_rep = next(iter(samples["data"][f"s{ROOT_SEEDS[0]}"]["per_model"].values()))["replicates"]
    level.update({
        "axis": axis, "level_name": name, "config_id": name,
        "value": value, "control_value": CONTROL_VALUE[axis], "control": rel(CONTROL),
        "control_note": (f"level of axis {axis} relative to the adopted control fd8-m201; changes "
                         "only that property"),
        "parameters": {"M": m_grid, "N": n_rep, "P": P_C, "p": ORDER,
                       "sigma": float(value) if axis == "noise" else 0.0,
                       "q": int(value) if axis == "estimator" else 1},
        "N": n_rep, "M": m_grid,
        "window": (f"[0, stop], full simulation period; {m_grid} times t_k = k stop/{m_grid - 1} "
                   f"at full-grid indices 0, {FULL_STRIDE * LAST // (m_grid - 1)}, ..., "
                   f"{M_FULL - 1} of numpy.linspace(0, stop, {M_FULL})"),
        "full_grid_indices": rs["full_grid_indices"],
        "full_grid_indices_rule": "retained rows at the listed full-grid indices",
        "row_set": rs, "times_per_replicate": t_per, "rows_per_equation": n_rep * t_per,
        "estimator": est, "equation_list": eq_list, "equations": len(eq_list),
        "random_seeds": {**clevel["random_seeds"], "kept_draw_indices": kept_all,
                         "noise_seeds": noise_seeds or None},
        "samples": samples["data"], "samples_bm": samples["data-bm"],
        "models_with_failures": failures, "selection_check": sel,
        "control_level_json_sha256": ctl.level_json_sha256,
        **data_provenance, "sha256": hashes, "command": command,
        "wall_s": round(time.time() - t_start, 2)})
    if axis == "noise":
        level["noise_spawn_branch"] = ctl.branch
    if extra_level:
        level.update(extra_level)
    write_json(level_dir / "level.json", level)
    print(f"wrote {rel(level_dir)}/level.json", flush=True)
    return level_dir


def a_rule(axis: str, value) -> str:
    return {"n": f"first N = {value} of the control's 20 kept replicates",
            "m": f"M = {value} uniform times, an exact subset of the control's 201 times",
            "noise": f"X (1 + sigma e), sigma = {value!r}, one seeded realization per sample",
            "estimator": f"order-8 finite difference at step q = {value} h_c"}[axis]


# ---------------------------------------------------------------------------------------------
# Pilot (data only, in memory)
# ---------------------------------------------------------------------------------------------


def control_design(ctl: Control) -> dict:
    return {k: {2: lp.design(c["stored_X"], 2)} for k, c in ctl.data.items()}


def measure(ctl: Control, cdes: dict, axis: str, value) -> dict:
    models, eqs = [], []
    ridx = retained_idx(axis, value)
    for seed in ROOT_SEEDS:
        for mid in ALL_MODELS:
            c = ctl.data[(seed, mid)]
            a = level_arrays(ctl, axis, value, mid, seed)
            n = a["X"].shape[0]
            yc = c["dXdt"][:n][:, ridx - FIRST, :]
            if not np.array_equal(a["t"], c["t"][ridx]):
                raise SystemExit(f"{seed} {mid}: level t differs from the control grid subset")
            rec = {"seed": seed, "model_id": mid, **a["dfr"],
                   "kept_draw_indices_used": a["kept"],
                   "draw_stream_child": c["child"],
                   "times_per_replicate": int(a["t"].size),
                   "rows_per_equation": int(n * a["t"].size),
                   "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(a["dXdt"]))),
                   "X_nonfinite_entries": int(np.sum(~np.isfinite(a["X"]))),
                   "X_negative_entries": int(np.sum(a["X"] < 0)), "design": {}}
            rec.update(a["extra"])
            st = lp.design(a["X"], 2)
            cd = cdes[(seed, mid)][2]
            st["sigma_min_ratio_to_control"] = (st["sigma_min"] / cd["sigma_min"]
                                                if st.get("finite") and cd["sigma_min"] > 0 else None)
            rec["design"]["deg2"] = st
            models.append(rec)
            for j, sp in enumerate(a["species"]):
                yl, y0 = a["dXdt"][..., j], yc[..., j]
                den = float(np.linalg.norm(y0))
                delta = (float(np.linalg.norm(yl - y0)) / den
                         if np.all(np.isfinite(yl)) and den > 0 else None)
                eqs.append({"seed": seed, "model_id": mid, "variable": sp, "delta": delta,
                            "rows": int(yl.size), "y_L_nonfinite": int(np.sum(~np.isfinite(yl)))})
    return {"value": value, "models": models, "equations": eqs}


def m_min() -> dict:
    """Smallest M at which the control estimator (fd_operator_u(8, M)) is defined."""
    probe = {}
    for m in sorted(set(range(2, 12)) | set(CANDIDATES["m"])):
        try:
            d = pp.fd_operator_u(ORDER, m)[0]
            probe[m] = {"defined": True, "poly_check": poly_check(d),
                        "divides_200": LAST % (m - 1) == 0}
        except Exception as exc:       # noqa: BLE001 - recorded
            probe[m] = {"defined": False, "reason": f"{type(exc).__name__}: {str(exc)[:80]}",
                        "divides_200": LAST % (m - 1) == 0}
    first_any = min(m for m, v in probe.items() if v["defined"])
    first_set = min(m for m in CANDIDATES["m"] if probe[m]["defined"])
    return {"M_min": first_set, "M_min_any_integer": first_any, "probe": probe,
            "rule": ("the smallest M of the candidate set {3, 5, 6, 9, 11, 21, 26, 41, 51, 101} at "
                     "which srcontrol.perturb_e_pilot.fd_operator_u(8, M) is defined (the 9-point "
                     "stencil needs M >= 9; (M - 1) | 200 holds for every candidate)")}


def q_scan() -> dict:
    qs = list(range(1, LAST + 1))
    defined, per_q = [], {}
    for q in qs:
        try:
            d, starts = step_operator_u(q)
        except ValueError:
            continue
        defined.append(q)
        off = [k for k in range(M_C) if (k - starts[k]) % q]
        idx_ok = all(0 <= a and a + ORDER * q <= LAST for a in starts)
        per_q[q] = {"poly_check": poly_check(d), "stencil_indices_inside": bool(idx_ok),
                    "min_index": int(min(starts)), "max_index": int(max(starts) + ORDER * q),
                    "rows_centered": int(sum(1 for k in range(M_C)
                                             if starts[k] == k - HALF * q)),
                    "rows_off_node_201": len(off),
                    "retained_rows_off_node": sum(1 for k in off if k >= FIRST)}
    q_max = max(defined)
    return {"q_max": q_max, "defined_q": [min(defined), q_max],
            "defined_contiguous": defined == list(range(1, q_max + 1)),
            "first_undefined_q": min(q for q in qs if q not in defined),
            "criterion": ("the 9-point stencil t_a, t_(a+q), ..., t_(a+8q) fits inside t_0..t_200 "
                          "at every one of the 201 control times: 8 q <= 200; q_max = 25"),
            "q1_operator_equals_control_operator": bool(np.array_equal(step_operator_u(1)[0],
                                                                       fd8_operator(M_C))),
            "per_q": per_q}


def pilot(ctl: Control, axis: str, command: str, vm: dict, mm: dict) -> dict:
    t_start = time.time()
    out_dir = AXES_ROOT / axis / "pilot"
    if (out_dir / "pilot.json").exists():
        raise SystemExit(f"{rel(out_dir / 'pilot.json')} exists; not overwritten")
    cc = ctl.checks_summary()
    if not cc["all_pass"]:
        raise SystemExit(f"control checks failed for {cc['failed']}; pilot not run")
    cdes = control_design(ctl)
    cands, summaries = [], []
    for v in CANDIDATES[axis]:
        if axis == "m":
            try:
                m_stride(v)
            except ValueError as exc:
                cands.append({"value": v, "defined": False, "reason": str(exc)})
                continue
        if axis == "estimator":
            try:
                step_operator_u(v)
            except ValueError as exc:
                cands.append({"value": v, "defined": False, "reason": str(exc)})
                continue
        res = measure(ctl, cdes, axis, v)
        s = lp.summarize(res)
        s["value"] = v
        if axis == "noise":
            s["sign_flipped_entries_total"] = int(sum(m["sign_flipped_entries_201_grid"]
                                                      for m in res["models"]))
        if axis == "n":
            s["draws_failures_replicates"] = {
                f"{m['seed']}:{m['model_id']}": [m["draws"], m["failures"], m["replicates"]]
                for m in res["models"]}
        if axis == "m":
            s["operator_poly_check"] = poly_check(fd8_operator(int(v)))
            s["control_grid_stride"] = m_stride(v)
        if axis == "estimator":
            s["operator_poly_check"] = poly_check(step_operator_u(v)[0])
            s["rows_off_node_201"] = res["models"][0]["rows_off_node_201"]
            s["retained_rows_off_node"] = res["models"][0]["retained_rows_off_node"]
        s["draws_total"] = int(sum(m["draws"] for m in res["models"]))
        s["failures_total"] = int(sum(m["failures"] for m in res["models"]))
        s["replicates_total"] = int(sum(m["replicates"] for m in res["models"]))
        cands.append({"value": v, "defined": True, "summary": s, "models": res["models"],
                      "equations": res["equations"]})
        summaries.append(s)
    audit = audit_record()
    if audit["forbidden_opened"]:
        raise SystemExit(f"data-only: forbidden files opened {audit['forbidden_opened']}")
    doc = {"axis": axis, "command": command,
           "generated_at": now_utc(), "control": rel(CONTROL), "control_value": CONTROL_VALUE[axis],
           "candidate_values": CANDIDATES[axis],
           "candidates_formed": [c["value"] for c in cands if c["defined"]],
           "candidates_not_formed": [c["value"] for c in cands if not c["defined"]],
           "root_seeds": list(ROOT_SEEDS),
           "draw_stream": {mid: ctl.data[(ROOT_SEEDS[0], mid)]["child"] for mid in ALL_MODELS},
           "kept_draw_indices": {f"s{s}": {mid: ctl.data[(s, mid)]["kept"] for mid in ALL_MODELS}
                                 for s in ROOT_SEEDS},
           "data_only": ("data-only: no deposited_rhs, target error against deposited_rhs, L_dep, "
                         "thresholds or recovery count read or computed; data/models.json read "
                         "for model_id, stratum and index; candidates_gate.json for 'order' "
                         "only; files opened listed in file_audit"),
           "own_times_only": ("every level target is formed from the level's own times only (the "
                              "m201 source's 201 times or their M-point subset); the 1601-time "
                              "states are not read"),
           "pysr_roadrunner_absent": "pysr" not in sys.modules and "roadrunner" not in sys.modules,
           "delta_definition": ("delta = ||y_L - y_C|| / ||y_C|| over the level's retained rows of one "
                                "(sample, equation); y_C = the control target (order-8 finite "
                                "difference on the 201 control times, stored dXdt) at the same "
                                "times and replicates"),
           "design_definition": ("degree-2 monomials of the model's dynamic species with the constant "
                                 "column, columns scaled to unit 2-norm, on the level's retained "
                                 "rows; sigma_min_ratio_to_control = sigma_min / sigma_min(control "
                                 "design on its 20 x 199 rows); rank at tol = max(n_rows, n_cols) "
                                 "eps sigma_max (srcontrol.perturb_c_level_pilot.design)"),
           "control_checks": cc,
           **ps.provenance_record(vm, mm), "sha256": script_sha256_map(),
           "file_audit": audit, "candidates": cands}
    if axis == "m":
        doc["M_min"] = m_min()
    if axis == "estimator":
        doc["q_max"] = q_scan()
    if axis == "noise":
        doc["noise_spawn_branch"] = ctl.branch
        doc["noise_index_rule"] = ("i = data/models.json index; 20 + candidates_gate.json order "
                                   "index for BioModels; sigma = 2^-k, k = 1..14; e drawn with shape "
                                   "(20, 201, S), one realization per (seed, model) shared by every "
                                   "sigma and restart")
        doc["noise_seeds"] = {f"{s}:{mid}": {"entropy": s, "spawn_key": [ctl.branch,
                                                                          lv.draw_index(mid, ctl.tables)]}
                              for s in ROOT_SEEDS for mid in ALL_MODELS}
    doc["wall_s"] = round(time.time() - t_start, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "pilot.json", doc)
    (out_dir / "pilot.md").write_text(pilot_md(doc, summaries, axis, command))
    print(f"wrote {rel(out_dir / 'pilot.json')} and pilot.md", flush=True)
    for c in cands:
        if not c["defined"]:
            print(axis, c["value"], "not formed:", c["reason"], flush=True)
            continue
        s = c["summary"]
        d = s["delta"]
        print(axis, s["value"], "rows/eq", s["rows_per_equation"], "delta med",
              None if not d.get("n") else f"{d['median']:.3e}", "ratio med",
              s["design"]["deg2"]["sigma_min_ratio_to_control"].get("median"), flush=True)
    return doc


def pilot_md(doc: dict, summaries: list, axis: str, command: str) -> str:
    extra = []
    if axis == "noise":
        extra = [("sign-flipped entries", lambda s: s["sign_flipped_entries_total"])]
    if axis == "estimator":
        extra = [("retained rows off-node", lambda s: s["retained_rows_off_node"])]
    extra += [("draws/failures/replicates", lambda s: f"{s['draws_total']}/{s['failures_total']}/"
                                                       f"{s['replicates_total']}")]
    head = [f"# Axis {axis} pilot on the adopted control fd8-m201 (data only)",
            "", f"Command: `{command}`.", "",
            "Candidate values: " + ", ".join(f"{v:.6g}" for v in doc["candidate_values"]) + ".", ""]
    if doc["candidates_not_formed"]:
        reasons = {c["value"]: c["reason"] for c in doc["candidates"] if not c["defined"]}
        head += ["Candidate values not formed: "
                 + "; ".join(f"{v} ({reasons[v]})" for v in doc["candidates_not_formed"]) + ".", ""]
    else:
        head += ["Every candidate value was formed.", ""]
    if axis == "m":
        mm_ = doc["M_min"]
        head += [f"M_min = {mm_['M_min']} (smallest candidate M at which fd_operator_u(8, M) is "
                 f"defined; smallest integer M: {mm_['M_min_any_integer']}).", ""]
    if axis == "estimator":
        q = doc["q_max"]
        head += [f"q_max = {q['q_max']} (largest q with 8 q <= 200; defined set {q['defined_q']}, "
                 f"contiguous {q['defined_contiguous']}; first undefined q {q['first_undefined_q']}; "
                 f"q = 1 operator equals the control operator: "
                 f"{q['q1_operator_equals_control_operator']}).", ""]
    tab = lp.table(summaries, {"n": "N", "m": "M", "noise": "sigma", "estimator": "q"}[axis],
                   extra_cols=extra)
    defs = ("Definitions. Pairs are (sample, equation), 3 samples x 37 equations = 111. "
            + doc["delta_definition"] + "; quartiles over the defined pairs. Design: "
            + doc["design_definition"] + "; `rank-def` counts (sample, model) pairs short of full "
            "column rank (30 pairs).")
    prov = ["", "## Provenance", "",
            f"- generated {doc['generated_at']}",
            f"- `data/verify_manifest.py` exit code {doc['verify_manifest_exit_code']}, manifest_hash "
            f"`{doc['manifest_hash']}`",
            f"- runs/perturb-c/models/ manifest exit code {doc['models_manifest_verify_exit_code']}, "
            f"manifest_hash `{doc['models_manifest_hash']}`",
            f"- root sample seeds {doc['root_seeds']}; draw-stream child and kept draw indices per "
            "model in pilot.json",
            f"- control checks: {doc['control_checks']['pass']} of {doc['control_checks']['pairs']} "
            "(seed, model) pass",
            f"- data-only: {doc['data_only']}; forbidden files opened: "
            f"{len(doc['file_audit']['forbidden_opened'])}",
            f"- pysr and roadrunner absent: {doc['pysr_roadrunner_absent']}",
            "- sha256 of the modules in pilot.json"]
    return "\n".join(head + [tab, "", defs] + prov) + "\n"


# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_axes",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--axis", choices=AXES, required=True)
    w.add_argument("--value", required=True)
    w.add_argument("--level-name", default=None)
    p = sub.add_parser("pilot")
    p.add_argument("--axis", choices=AXES, default=None)
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_axes"]
                       + list(sys.argv[1:] if argv is None else argv))
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    _AUDIT["on"] = True
    ctl = Control()
    axes = [args.axis] if getattr(args, "axis", None) else list(AXES)
    if args.cmd == "write":
        value = parse_value(args.axis, args.value)
        name = args.level_name or level_name(args.axis, value)
        if name in RESERVED_NAMES:
            raise SystemExit(f"level name {name} is reserved")
        ladder = AXES_ROOT / args.axis / "ladder.json"
        if not ladder.exists():
            raise SystemExit(f"{rel(ladder)} missing: a ladder is declared before any level of its "
                             "axis is written")
        write_level(ctl, args.axis, value, name, command, vm, mm, script_sha256_map(),
                    {"ladder": {"file": rel(ladder), "file_sha256": sha(ladder)}})
    elif args.cmd == "pilot":
        for a in axes:
            pilot(ctl, a, command, vm, mm)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
