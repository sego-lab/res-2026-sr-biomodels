"""perturb-d axes n, m, noise and estimator on the control m101-n40: non-integrating level
generator, generator check at the control setting and data-only pilots.

    .venv/bin/python -m srcontrol.perturb_d_axes write --axis <n|m|noise|estimator> --value <v> \\
        [--level-name <name>]
        # writes runs/perturb-d/axes/<axis>/<level>/{data,data-bm}/s<seed>/<model>.npz + meta.json and
        # <level>/level.json
    .venv/bin/python -m srcontrol.perturb_d_axes pilot [--axis <axis>]
        # data-only pilot in memory; writes runs/perturb-d/axes/<axis>/pilot/pilot.json and pilot.md

Control (runs/perturb-d/control/adopted.json): runs/perturb-d/early/m101-n40/{data,data-bm}/
s<seed>/<model>.npz: 101 times t_0, ..., t_100 of perturb-c's 1601-point grid (dt_c = stop / 1600), N = 40
replicates, P = 25, dXdt = srcontrol.perturb_c_level.central_h1 on the 101-point grid (central difference
at h = dt_c, one-sided second-order ends), retained rows 1, ..., 100 (t_0 dropped). The stored arrays
omit t_0. This module reconstructs t_0 and X(t_0) without integrating: t_0 = 0 and
X(t_0) = sbml_initial_values (1 + u_j) for each kept draw j, u = rng.uniform(-0.25, 0.25, size=S) from
default_rng(SeedSequence(seed).spawn(20 | 27)[child]) in draw order (the draw stream of
srcontrol.perturb_c_level_int.integrate, whose code is not called). The reconstruction is accepted for a
(seed, model) only if central_h1 on [t_0, ..., t_100] reproduces the stored dXdt by numpy.array_equal
and t equals numpy.linspace(0, stop, 1601)[:101]; otherwise the run stops.

Levels (each changes one property of the control):

  n          first N of the 40 kept replicates; t, X, dXdt re-estimated on the 101-point grid.
  m          M with (M - 1) | 100 (M >= 3): states at 101-grid indices 0, q', 2q', ..., 100,
             q' = 100 / (M - 1); central_h1 on that M-point grid (h = q' dt_c on its own times);
             retained rows 1, ..., M - 1 (t_0 of the M-grid dropped).
  noise      X_sigma = X (1 + sigma e) at all 101 times, e = default_rng(SeedSequence(entropy=seed,
             spawn_key=(NOISE_SPAWN_BRANCH, i))).standard_normal((40, 101, S)); NOISE_SPAWN_BRANCH read
             from srcontrol/perturb.py as text; i = data/models.json index, or 20 + the
             candidates_gate.json order index for a BioModels model; central_h1 on the noisy 101-point
             array; retained rows 1, ..., 100; stored X is the noisy slice.
  estimator  integer q = h / dt_c: perturb-c's step-q operator (srcontrol.perturb_c_level.step_operator:
             central in the interior, second-order one-sided forward / backward stencils at step q at
             the ends; a row whose stencil leaves [0, 100] is nan) on the 101 times; retained rows
             1, ..., 100. Definedness criterion (perturb-c's estimator axis): every one of the 101
             grid points has a stencil inside [0, 100].

Every estimator forms its target from the level's own times only. No deposited
equation, target error, threshold or recovery count is read: data/models.json is read for
model_id, stratum and index only, candidates_gate.json for its 'order' list only. Imports neither pysr
nor roadrunner (asserted).

Provenance: data/verify_manifest.py and runs/perturb-c/models/ manifest hashes in every stored file; root
seeds, draw-stream child per model and every noise seed; script sha256 in every stored file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_c_level as lv
import srcontrol.perturb_c_level_pilot as lp
import srcontrol.perturb_d_screen as ps
from srcontrol.estimate import central_operator
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

MODULE = "srcontrol/perturb_d_axes.py"
REPO_ROOT = ps.REPO_ROOT
AXES_ROOT = ps.RUNS_D / "axes"
CONTROL = ps.RUNS_D / "early" / "m101-n40"
ROOT_SEEDS = lv.ROOT_SEEDS
MODELS_DATA, MODELS_BM = lv.MODELS_DATA, lv.MODELS_BM
ALL_MODELS = MODELS_DATA + MODELS_BM
AXES = ("n", "m", "noise", "estimator")
N_C, M_C, P_C = 40, 101, 25.0
M_FULL = 1601
DT_STRIDE = 1                      # control times are consecutive full-grid indices 0, ..., 100
LAST = M_C - 1
CONTROL_VALUE = {"n": 40, "m": 101, "noise": 0.0, "estimator": 1}
CANDIDATES = {
    "n": [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30],
    "m": [3, 5, 6, 11, 21, 26, 51],
    "noise": [2.0 ** -k for k in range(1, 15)],
    "estimator": [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25],
}
SCRIPT_FILES = {
    MODULE: "this module",
    "srcontrol/perturb_d_early.py": "generator of the control samples (adopted control m101-n40)",
    "srcontrol/perturb_d_screen.py": "imported unchanged (manifests, provenance_record, write_json, sha256_file)",
    "srcontrol/perturb_c_level.py": "imported unchanged (central_h1, step_operator, apply_operator, "
                                    "defined_rows, draw_index, noise_spawn_branch, "
                                    "model_index_tables)",
    "srcontrol/perturb_c_level_pilot.py": "imported unchanged (design, quart, summarize, table)",
    "srcontrol/perturb_c_level_int.py": "imported unchanged by perturb_d_screen (check_manifests); "
                                        "integrate is not called",
    "srcontrol/estimate.py": "estimator module (central_operator, Estimator)",
    "srcontrol/perturb.py": "NOISE_SPAWN_BRANCH, read as text",
    "srcontrol/perturb_c_synth.py": "draw stream definition (perturb-c), not called",
    "srcontrol/perturb_c_bm_synth.py": "draw stream definition (BioModels, perturb-c), not called",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest check",
    "srcontrol/gap_report.py": "data/verify_manifest.py wrapper",
    "srcontrol/score.py": "_clean (json cleaning)",
    "srcontrol/recovery.py": "MODELS_PATH, REPO_ROOT",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    return lv.rel(p)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def script_sha256_map() -> dict:
    return {f: sha(REPO_ROOT / f) for f in SCRIPT_FILES}


# ---------------------------------------------------------------------------------------------
# Control arrays (reconstructed t_0, no integration)
# ---------------------------------------------------------------------------------------------


class Control:
    """Per (seed, model): 101-time t and X (40, 101, S), stored target (40, 100, S), records."""

    def __init__(self):
        self.tables = lv.model_index_tables()
        self.branch = lv.noise_spawn_branch()
        self.data = {}
        for seed in ROOT_SEEDS:
            for mid in ALL_MODELS:
                self.data[(seed, mid)] = self._load(seed, mid)

    def stream(self, mid: str) -> tuple[int, int]:
        """(spawn count, child index) of the draw stream of a model."""
        i = lv.draw_index(mid, self.tables)
        return (20, i) if mid in MODELS_DATA else (27, i)

    def _load(self, seed: int, mid: str) -> dict:
        d = CONTROL / lv.group(mid) / f"s{seed}"
        meta = json.loads((d / "meta.json").read_text())
        rec = meta["models"][mid]
        arr = lv.load_npz(d / f"{mid}.npz")
        n_kept = len(rec["kept_draw_indices"])
        if n_kept != N_C or arr["X"].shape[0] != N_C or arr["t"].size != M_C - 1:
            raise SystemExit(f"{rel(d)}/{mid}: shape {arr['X'].shape}, kept {n_kept}")
        spawn, child_i = self.stream(mid)
        child = np.random.SeedSequence(seed).spawn(spawn)[child_i]
        s = arr["X"].shape[2]
        u = np.random.default_rng(child).uniform(-P_C / 100.0, P_C / 100.0,
                                                 size=(max(rec["kept_draw_indices"]) + 1, s))
        x0 = np.array(rec["sbml_initial_values"], dtype=float) * (1.0 + u[rec["kept_draw_indices"]])
        t = np.concatenate([[0.0], arr["t"]])
        x = np.concatenate([x0[:, None, :], arr["X"]], axis=1)
        if not np.array_equal(t, np.linspace(0.0, float(rec["stop"]), M_FULL)[:M_C]):
            raise SystemExit(f"{seed} {mid}: t differs from linspace(0, stop, 1601)[:101]")
        if not np.array_equal(lv.central_h1(t, x)[:, 1:, :], arr["dXdt"]):
            raise SystemExit(f"{seed} {mid}: reconstructed t_0 state does not reproduce the stored "
                             "target")
        return {"t": t, "X": x, "dXdt": arr["dXdt"], "species": arr["species"], "record": rec,
                "stored_t": arr["t"], "stored_X": arr["X"], "path": rel(d),
                "child": {"spawn_count": spawn, "child_index": child_i, "entropy": child.entropy,
                          "spawn_key": list(child.spawn_key), "bit_generator": "PCG64"}}


# ---------------------------------------------------------------------------------------------
# Level arrays
# ---------------------------------------------------------------------------------------------


def m_stride(m: int) -> int:
    if m < lv.M_MIN or LAST % (m - 1):
        raise ValueError(f"M = {m}: need M >= {lv.M_MIN} and (M - 1) | {LAST}")
    return LAST // (m - 1)


def retained_idx(axis: str, value) -> np.ndarray:
    """Control-grid (0..100) indices of the level's retained times."""
    if axis == "m":
        return np.arange(0, M_C, m_stride(int(value)))[1:]
    return np.arange(1, M_C)


def level_arrays(ctl: Control, axis: str, value, mid: str, seed: int) -> dict:
    c = ctl.data[(seed, mid)]
    t, x, rec = c["t"], c["X"], c["record"]
    kept = list(rec["kept_draw_indices"])
    out = {"species": c["species"], "extra": {}, "record": rec, "kept": kept,
           "dfr": {"draws": rec["draws"], "failures": rec["failures"], "replicates": N_C}}
    if axis == "n":
        n = int(value)
        if not 1 <= n <= N_C:
            raise ValueError(f"N = {n} outside [1, {N_C}]")
        d = lv.central_h1(t, x[:n])
        out.update(t=t[1:], X=x[:n, 1:, :], dXdt=d[:, 1:, :], kept=kept[:n])
        draws = kept[n - 1] + 1
        out["dfr"] = {"draws": draws, "failures": draws - n, "replicates": n}
        out["derivation"] = f"first {n} kept replicates; central_h1 on the 101-point grid; rows 1..100"
    elif axis == "m":
        m = int(value)
        qp = m_stride(m)
        idx = np.arange(0, M_C, qp)
        t_m, x_m = t[idx], x[:, idx, :]
        d = lv.central_h1(t_m, x_m)
        out.update(t=t_m[1:], X=x_m[:, 1:, :], dXdt=d[:, 1:, :])
        out["extra"]["control_grid_stride"] = qp
        out["derivation"] = (f"states at control-grid indices 0, {qp}, ..., {LAST} ({m} times); "
                             f"central_h1 on that {m}-point grid (h = {qp} dt_c); retained rows "
                             f"1, ..., {m - 1}")
    elif axis == "noise":
        sigma = float(value)
        if sigma < 0:
            raise ValueError("sigma < 0")
        i = lv.draw_index(mid, ctl.tables)
        ss = lv.noise_seed(seed, i, ctl.branch)
        e = np.random.default_rng(ss).standard_normal(x.shape)
        xn = x * (1.0 + sigma * e)
        d = lv.central_h1(t, xn)
        out.update(t=t[1:], X=xn[:, 1:, :], dXdt=d[:, 1:, :])
        out["extra"]["noise_seed"] = {
            "entropy": ss.entropy, "spawn_key": list(ss.spawn_key), "bit_generator": "PCG64",
            "draw": "default_rng(SeedSequence(entropy, spawn_key)).standard_normal(X.shape)",
            "X_shape": list(x.shape)}
        out["extra"]["sign_flipped_entries_101_grid"] = int(np.sum(1.0 + sigma * e <= 0))
        out["derivation"] = (f"X (1 + {sigma!r} e) at the 101 times; central_h1 on the noisy "
                             "101-point array; rows 1..100; stored X is the noisy slice")
    elif axis == "estimator":
        q = int(value)
        if q < 1 or q != value:
            raise ValueError("q must be a positive integer")
        d = lv.apply_operator(lv.step_operator(M_C, q), t, x)
        out.update(t=t[1:], X=x[:, 1:, :], dXdt=d[:, 1:, :])
        out["extra"]["all_101_points_defined"] = bool(lv.defined_rows(M_C, q).all())
        out["extra"]["retained_rows_defined"] = bool(lv.defined_rows(M_C, q)[1:].all())
        out["derivation"] = (f"step-{q} central difference (h = {q} dt_c) on the 101 times, "
                             f"one-sided second-order ends at step {q}; rows 1..100")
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
        return {"id": f"central_h{q}", "family": "central_difference",
                "params": {"h_over_dt_c": q}, "module": "srcontrol/perturb_c_level.py (step_operator)",
                "grid": "the 101 control times; the row-set slice is applied to its output"}
    m = int(value) if axis == "m" else M_C
    return {"id": lv.SPEC["id"], "family": lv.SPEC["family"], "params": dict(lv.SPEC["params"]),
            "module": "srcontrol/estimate.py", "grid": f"the {m}-point grid of the level's own times"}


# ---------------------------------------------------------------------------------------------
# Level writing
# ---------------------------------------------------------------------------------------------


def write_level(ctl: Control, axis: str, value, name: str, command: str, vm: dict, mm: dict,
                hashes: dict) -> Path:
    level_dir = AXES_ROOT / axis / name
    if (level_dir / "level.json").exists():
        raise SystemExit(f"{rel(level_dir)}/level.json exists; remove it to regenerate")
    samples = {"data": {}, "data-bm": {}}
    models_public, eq_list = [], []
    data_provenance = ps.provenance_record(vm, mm)
    for seed in ROOT_SEEDS:
        for grp, mids in (("data", MODELS_DATA), ("data-bm", MODELS_BM)):
            out = level_dir / grp / f"s{seed}"
            if (out / "meta.json").exists():
                raise SystemExit(f"{rel(out)}/meta.json exists")
            out.mkdir(parents=True, exist_ok=True)
            models_meta, per_model, t_s = {}, {}, None
            for mid in mids:
                a = level_arrays(ctl, axis, value, mid, seed)
                t_s = a["t"]
                np.savez(out / f"{mid}.npz", t=a["t"], X=a["X"], dXdt=a["dXdt"],
                         species=np.array(a["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    d_w = np.array(z["dXdt"])
                    check = {"shape": list(z["X"].shape),
                             "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                             "t_identical": bool(np.array_equal(z["t"], a["t"])),
                             "X_identical": bool(np.array_equal(z["X"], a["X"])),
                             "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w)))}
                if not (check["t_identical"] and check["X_identical"]):
                    raise SystemExit(f"{rel(out)}/{mid}: write check failed {check}")
                c = ctl.data[(seed, mid)]
                rec = {"model_id": mid, "species": a["species"], **a["dfr"],
                       "kept_draw_indices": a["kept"],
                       "replicates_used": int(a["X"].shape[0]),
                       "sbml_initial_values": a["record"]["sbml_initial_values"],
                       "stop": a["record"]["stop"], "draw_stream": c["child"],
                       "control_sample": c["path"], "derivation": a["derivation"], "check": check,
                       **a["extra"]}
                models_meta[mid] = rec
                per_model[mid] = {k: a["dfr"][k] for k in ("draws", "failures", "replicates")}
                if seed == ROOT_SEEDS[0]:
                    stratum = ctl.tables[0][mid][1] if mid in MODELS_DATA else "BioModels"
                    models_public.append({"model_id": mid, "stratum": stratum,
                                          "dynamic_species": a["species"],
                                          "equations": len(a["species"]), "group": grp})
                    eq_list += [f"{mid}:{s}" for s in a["species"]]
            n_rep = models_meta[mids[0]]["replicates_used"]
            meta = {"command": command, "axis": axis, "level_name": name,
                    "value": value, "seed": seed, "P": P_C, "N": n_rep, "M": int(t_s.size),
                    "row_set": {"rule": "control-grid times 1, ..., 100 for axes n, noise, estimator; "
                                        "M-grid times 1, ..., M - 1 for axis m (t_0 dropped)",
                                "times_per_replicate": int(t_s.size),
                                "rows_per_equation": int(n_rep * t_s.size)},
                    "estimator": level_estimator(axis, value), "control": rel(CONTROL),
                    "root_seed": seed, **data_provenance, "sha256": hashes, "model_ids": list(mids),
                    "models": models_meta}
            if axis == "noise":
                meta["noise"] = {"sigma": float(value), "spawn_branch": ctl.branch,
                                 "spawn_branch_source": "srcontrol/perturb.py NOISE_SPAWN_BRANCH "
                                                        "(read as text via ast)",
                                 "index_rule": "i = data/models.json index; 20 + candidates_gate."
                                               "json order index for BioModels"}
            write_json(out / "meta.json", meta)
            samples[grp][f"s{seed}"] = {"path": rel(out), "seed": seed, "per_model": per_model}
    first = samples["data"][f"s{ROOT_SEEDS[0]}"]
    n_rep = next(iter(first["per_model"].values()))["replicates"]
    t_per = int(retained_idx(axis, value).size)
    level = {"axis": axis, "level_name": name, "value": value,
             "control_value": CONTROL_VALUE[axis], "control": rel(CONTROL), "P": P_C, "N": n_rep,
             "M": int(value) if axis == "m" else M_C, "times_per_replicate": t_per,
             "rows_per_equation": n_rep * t_per, "estimator": level_estimator(axis, value),
             "model_list": list(ALL_MODELS), "models": models_public, "equations": len(eq_list),
             "equation_list": eq_list, "root_seeds": list(ROOT_SEEDS),
             "samples": samples["data"], "samples_bm": samples["data-bm"],
             "samples_note": "samples: the data/models.json models; samples_bm: BIOMD0000001047, "
                             "BIOMD0000000900",
             **data_provenance, "sha256": hashes, "command": command}
    if axis == "noise":
        level["noise_spawn_branch"] = ctl.branch
    write_json(level_dir / "level.json", level)
    print(f"wrote {rel(level_dir)}/level.json", flush=True)
    return level_dir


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
            yc = c["dXdt"][:n][:, ridx - 1, :]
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
    """Smallest M at which central_h1 / central_operator is defined (probed on M = 1, 2, 3)."""
    probe = {}
    for m in (1, 2, 3):
        try:
            central_operator(m)
            x = np.zeros((1, m, 1))
            lv.central_h1(np.linspace(0.0, 1.0, m), x)
            probe[m] = "defined"
        except Exception as exc:       # noqa: BLE001 - recorded
            probe[m] = f"undefined: {type(exc).__name__}: {str(exc)[:80]}"
    first = min(m for m, v in probe.items() if v == "defined")
    return {"M_min": first, "probe": probe,
            "note": "M = 2 has no interior point; (M - 1) | 100 also holds for M = 2 (q' = 100)"}


def q_scan() -> dict:
    qs = list(range(1, LAST + 1))
    all_def = [q for q in qs if lv.defined_rows(M_C, q).all()]
    ret_def = [q for q in qs if lv.defined_rows(M_C, q)[1:].all()]
    return {"q_max": max(all_def), "all_101_defined_q": [min(all_def), max(all_def)],
            "all_101_defined_contiguous": all_def == list(range(1, max(all_def) + 1)),
            "q_max_retained_rows_defined": max(ret_def),
            "criterion": "every one of the 101 control-grid points has a central or one-sided "
                         "second-order stencil inside [0, 100] (perturb-c's estimator axis: every "
                         "point of the full grid)",
            "first_undefined_q": min(q for q in qs if q not in all_def)}


def candidates_for(axis: str) -> list:
    return CANDIDATES[axis]


def pilot(ctl: Control, axis: str, command: str) -> dict:
    vm, mm = ps.manifests()
    cdes = control_design(ctl)
    extras = {"n": [], "m": [], "noise": [("sign-flipped", lambda s: s.get("_flip", "-"))],
              "estimator": []}
    cands, summaries = [], []
    for v in candidates_for(axis):
        if axis == "estimator" and not lv.defined_rows(M_C, int(v)).all():
            cands.append({"value": v, "defined": False})
            continue
        res = measure(ctl, cdes, axis, v)
        s = lp.summarize(res)
        s["value"] = v
        if axis == "noise":
            s["_flip"] = int(sum(m["sign_flipped_entries_101_grid"] for m in res["models"]))
            s["sign_flipped_entries_total"] = s["_flip"]
        if axis == "n":
            s["draws_failures_replicates"] = {
                f"{m['seed']}:{m['model_id']}": [m["draws"], m["failures"], m["replicates"]]
                for m in res["models"]}
        s["draws_total"] = int(sum(m["draws"] for m in res["models"]))
        s["failures_total"] = int(sum(m["failures"] for m in res["models"]))
        s["replicates_total"] = int(sum(m["replicates"] for m in res["models"]))
        cands.append({"value": v, "defined": True, "summary": s, "models": res["models"],
                      "equations": res["equations"]})
        summaries.append(s)
    doc = {"axis": axis, "command": command,
           "generated_at": now_utc(), "control": rel(CONTROL), "control_value": CONTROL_VALUE[axis],
           "candidate_values": candidates_for(axis),
           "candidates_formed": [c["value"] for c in cands if c["defined"]],
           "candidates_not_formed": [c["value"] for c in cands if not c["defined"]],
           "root_seeds": list(ROOT_SEEDS),
           "draw_stream": {mid: ctl.data[(ROOT_SEEDS[0], mid)]["child"] for mid in ALL_MODELS},
           "data_only": "data-only: no deposited_rhs, target error against deposited_rhs, L_dep, "
                           "thresholds or recovery count read or computed; data/models.json read for "
                           "model_id, stratum and index; candidates_gate.json for 'order' only",
           "pysr_roadrunner_absent": "pysr" not in sys.modules and "roadrunner" not in sys.modules,
           **ps.provenance_record(vm, mm), "sha256": script_sha256_map(), "candidates": cands}
    if axis == "m":
        doc["M_min"] = m_min()
    if axis == "estimator":
        doc["q_max"] = q_scan()
    if axis == "noise":
        doc["noise_spawn_branch"] = ctl.branch
        doc["noise_index_rule"] = ("i = data/models.json index; 20 + candidates_gate.json order "
                                   "index for BioModels; sigma = 2^-k")
    out_dir = AXES_ROOT / axis / "pilot"
    md = pilot_md(doc, summaries, axis, command)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot.json").write_text(json.dumps(_clean(doc), indent=1) + "\n")
    (out_dir / "pilot.md").write_text(md)
    print(f"wrote {rel(out_dir / 'pilot.json')} and pilot.md", flush=True)
    for s in summaries:
        d = s["delta"]
        print(axis, s["value"], "rows/eq", s["rows_per_equation"], "delta med",
              None if not d.get("n") else f"{d['median']:.3e}", "ratio med",
              s["design"]["deg2"]["sigma_min_ratio_to_control"].get("median"), flush=True)
    return doc


def pilot_md(doc: dict, summaries: list, axis: str, command: str) -> str:
    extra = []
    if axis == "noise":
        extra = [("sign-flipped entries", lambda s: s["sign_flipped_entries_total"])]
    extra += [("draws/failures/replicates", lambda s: f"{s['draws_total']}/{s['failures_total']}/"
                                                       f"{s['replicates_total']}")]
    head = [f"# Axis {axis} pilot on the adopted control m101-n40 (data only)", "",
            f"Command: `{command}`.", "",
            "Candidate values: " + ", ".join(f"{v:.6g}" for v in doc["candidate_values"]) + ".", ""]
    if doc["candidates_not_formed"]:
        head += ["Candidate values that could not be formed: "
                 + ", ".join(str(v) for v in doc["candidates_not_formed"]) + ".", ""]
    else:
        head += ["Every candidate value was formed.", ""]
    if axis == "m":
        mm_ = doc["M_min"]
        head += [f"M_min = {mm_['M_min']} (smallest M at which central_h1 is defined; probe "
                 f"{mm_['probe']}).", ""]
    if axis == "estimator":
        q = doc["q_max"]
        head += [f"q_max = {q['q_max']} (largest q with a stencil inside [0, 100] at every one of the "
                 f"101 control-grid points; defined set {q['all_101_defined_q']}, contiguous "
                 f"{q['all_101_defined_contiguous']}; first undefined q {q['first_undefined_q']}; "
                 f"largest q with the retained rows 1..100 defined {q['q_max_retained_rows_defined']}).",
                 ""]
    tab = lp.table(summaries, {"n": "N", "m": "M", "noise": "sigma", "estimator": "q"}[axis],
                   extra_cols=extra)
    defs = ("Definitions. Pairs are (sample, equation), 3 samples x 37 equations = 111. delta = "
            "||y_L - y_C|| / ||y_C|| over the level's retained rows of one (sample, equation), y_C = "
            "the control target (central difference at h = dt_c on the 101 control times) at the same "
            "times and replicates; quartiles over the defined pairs. Design: degree-2 monomials of "
            "the model's dynamic species with the constant column, columns scaled to unit 2-norm, on "
            "the level's retained rows (control: its 40 x 100 rows); `ratio` = sigma_min / "
            "sigma_min(control design); `rank-def` counts (sample, model) pairs short of full column "
            "rank at tol = max(n_rows, n_cols) eps sigma_max (30 pairs).")
    prov = ["", "## Provenance", "",
            f"- generated {doc['generated_at']}",
            f"- `data/verify_manifest.py` exit code {doc['verify_manifest_exit_code']}, manifest_hash "
            f"`{doc['manifest_hash']}`",
            f"- runs/perturb-c/models/ manifest exit code {doc['models_manifest_verify_exit_code']}, "
            f"manifest_hash `{doc['models_manifest_hash']}`",
            f"- root sample seeds {doc['root_seeds']}; draw-stream child per model in pilot.json",
            f"- data-only: {doc['data_only']}",
            f"- pysr and roadrunner absent: {doc['pysr_roadrunner_absent']}",
            "- sha256 of the modules in pilot.json"]
    return "\n".join(head + [tab, "", defs] + prov) + "\n"


# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_axes",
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
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_axes"]
                       + list(sys.argv[1:] if argv is None else argv))
    ctl = Control()
    axes = [args.axis] if getattr(args, "axis", None) else list(AXES)
    if args.cmd == "write":
        value = parse_value(args.axis, args.value)
        vm, mm = ps.manifests()
        write_level(ctl, args.axis, value, args.level_name or level_name(args.axis, value),
                    command, vm, mm, script_sha256_map())
    elif args.cmd == "pilot":
        for a in axes:
            pilot(ctl, a, command)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
