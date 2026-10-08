"""Data-only pilot measurements for perturb-c axes n, m, noise and estimator.

Used by runs/perturb-c/<axis>/pilot/pilot_axis_<axis>.py. Level arrays are formed in memory by
srcontrol.perturb_c_level.level_arrays (nothing is written under a level directory). Per pilot value
and sample:

  per model     draws, failures, replicates; rows per equation; a degree-2 (and, for axis n,
                degree-3) monomial design over the model's dynamic species (npz species array) with
                the constant column, on the level's retained rows, each column scaled to unit
                2-norm: sigma_max, sigma_min, condition number, numerical rank at
                tol = max(n_rows, n_cols) eps sigma_max, columns short of full column rank, and
                sigma_min / sigma_min(control design on the control's retained rows).
  per equation  delta = ||y_L - y_C|| / ||y_C|| over the level's retained rows, y_L the level target
                (dXdt of that species), y_C = central_h1 on the full 1601-point control grid at the
                same times and replicates.

Constraint 6: no deposited_rhs, no target error against deposited_rhs, no recovery count and no
thresholds.json value is read or computed. data/models.json is read for model_id and stratum only,
candidates_gate.json for its 'order' list only. Imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

import srcontrol.perturb_c_level as lv
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

DELTA_BOUNDS = (1e-3, 1e-2, 1e-1, 1.0)


def design(x: np.ndarray, degree: int) -> dict:
    """Normalized monomial design (total degree <= degree, constant included) on rows of x (R,T,S)."""
    rows = x.reshape(-1, x.shape[-1])
    s = rows.shape[1]
    cols = []
    for d in range(degree + 1):
        for combo in combinations_with_replacement(range(s), d):
            c = np.ones(rows.shape[0])
            for i in combo:
                c = c * rows[:, i]
            cols.append(c)
    a = np.stack(cols, axis=1)
    norms = np.linalg.norm(a, axis=0)
    a = a / np.where(norms > 0, norms, 1.0)
    if not np.all(np.isfinite(a)):
        return {"n_rows": int(a.shape[0]), "n_cols": int(a.shape[1]), "finite": False}
    sv = np.linalg.svd(a, compute_uv=False)
    smax = float(sv[0])
    smin = float(sv[-1]) if a.shape[0] >= a.shape[1] else 0.0
    tol = max(a.shape) * np.finfo(float).eps * smax
    rank = int(np.sum(sv > tol))
    return {"n_rows": int(a.shape[0]), "n_cols": int(a.shape[1]), "finite": True,
            "sigma_max": smax, "sigma_min": smin,
            "cond": (smax / smin) if smin > 0 else float("inf"),
            "rank": rank, "rank_deficit": int(a.shape[1] - rank),
            "zero_norm_columns": int(np.sum(norms == 0))}


def quart(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": float(v.min()), "q1": float(np.quantile(v, 0.25)),
            "median": float(np.median(v)), "q3": float(np.quantile(v, 0.75)),
            "max": float(v.max())}


class Context:
    """Control arrays and control design statistics, computed once."""

    def __init__(self, degrees=(2,)):
        self.tables = lv.model_index_tables()
        self.branch = lv.noise_spawn_branch()
        self.degrees = degrees
        self.full, self.yc_full, self.ctrl_design = {}, {}, {}
        for seed in lv.ROOT_SEEDS:
            for mid in lv.MODELS_DATA + lv.MODELS_BM:
                f = lv.load_full(mid, seed)
                self.full[(seed, mid)] = f
                self.yc_full[(seed, mid)] = lv.central_h1(f["t"], f["X"])
                c = lv.load_control(mid, seed)
                if not np.array_equal(self.yc_full[(seed, mid)][:, lv.K_C::lv.K_C], c["dXdt"]):
                    raise SystemExit(f"{seed} {mid}: control full-grid estimate differs from the "
                                     "stored control target")
                self.ctrl_design[(seed, mid)] = {d: design(c["X"], d) for d in degrees}


def measure(ctx: Context, axis: str, value) -> dict:
    """Per (sample, model) and per (sample, equation) records for one pilot value."""
    models, eqs = [], []
    full_idx = lv.retained_full_indices(axis, value)
    for seed in lv.ROOT_SEEDS:
        for mid in lv.MODELS_DATA + lv.MODELS_BM:
            a = lv.level_arrays(axis, value, mid, seed, ctx.tables, ctx.branch)
            n = a["X"].shape[0]
            yc = ctx.yc_full[(seed, mid)][:n][:, full_idx, :]
            if axis != "m":
                assert np.array_equal(a["t"], ctx.full[(seed, mid)]["t"][full_idx])
            rec = {"seed": seed, "model_id": mid, **a["dfr"],
                   "times_per_replicate": int(a["t"].size),
                   "rows_per_equation": int(n * a["t"].size),
                   "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(a["dXdt"]))),
                   "X_nonfinite_entries": int(np.sum(~np.isfinite(a["X"]))),
                   "X_negative_entries": int(np.sum(a["X"] < 0)),
                   "design": {}}
            for key, v in a["extra"].items():
                if key != "noise_seed":
                    rec[key] = v
            if "noise_seed" in a["extra"]:
                rec["noise_seed"] = a["extra"]["noise_seed"]
            for d in ctx.degrees:
                st = design(a["X"], d)
                c = ctx.ctrl_design[(seed, mid)][d]
                st["sigma_min_ratio_to_control"] = (st["sigma_min"] / c["sigma_min"]
                                                    if st.get("finite") and c["sigma_min"] > 0
                                                    else None)
                rec["design"][f"deg{d}"] = st
            models.append(rec)
            for j, sp in enumerate(a["species"]):
                yl, y0 = a["dXdt"][..., j], yc[..., j]
                den = float(np.linalg.norm(y0))
                if np.all(np.isfinite(yl)):
                    delta = float(np.linalg.norm(yl - y0)) / den if den > 0 else None
                else:
                    delta = None
                eqs.append({"seed": seed, "model_id": mid, "variable": sp, "delta": delta,
                            "rows": int(yl.size), "y_L_nonfinite": int(np.sum(~np.isfinite(yl)))})
    return {"value": value, "models": models, "equations": eqs}


def summarize(res: dict, degrees=(2,)) -> dict:
    d = [e["delta"] for e in res["equations"]]
    fin = [x for x in d if x is not None]
    out = {"value": res["value"], "pairs": len(d), "delta_defined": len(fin),
           "delta": quart(fin),
           "delta_count_le": {f"{b:g}": int(sum(x <= b for x in fin)) for b in DELTA_BOUNDS},
           "rows_per_equation": sorted({m["rows_per_equation"] for m in res["models"]}),
           "times_per_replicate": sorted({m["times_per_replicate"] for m in res["models"]}),
           "dXdt_nonfinite_models": int(sum(m["dXdt_nonfinite_entries"] > 0 for m in res["models"])),
           "X_negative_entries_total": int(sum(m["X_negative_entries"] for m in res["models"])),
           "design": {}}
    for deg in degrees:
        st = [m["design"][f"deg{deg}"] for m in res["models"]]
        out["design"][f"deg{deg}"] = {
            "cond": quart([s.get("cond") for s in st if s.get("finite")]),
            "sigma_min_ratio_to_control": quart([s.get("sigma_min_ratio_to_control") for s in st]),
            "rank_deficient_pairs": int(sum(s.get("rank_deficit", 1) > 0 for s in st)),
            "rank_deficient_list": [f"{m['seed']}:{m['model_id']}({s.get('rank')}/{s['n_cols']})"
                                    for m, s in zip(res["models"], st) if s.get("rank_deficit", 1) > 0],
            "nonfinite_designs": int(sum(not s.get("finite") for s in st)),
            "sample_model_pairs": len(st)}
    return out


def provenance(script: Path) -> dict:
    vm, mm = lv.manifests()
    hashes = lv.script_hashes()
    hashes["srcontrol/perturb_c_level_pilot.py"] = lv.sha256_file(Path(__file__))
    hashes[lv.rel(script)] = hashlib.sha256(script.read_bytes()).hexdigest()
    return {"generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
            "verify_manifest_output": vm["output"],
            "models_manifest_hash": mm["manifest_hash"],
            "models_manifest_verify_exit_code": mm["exit_code"],
            "root_seeds": list(lv.ROOT_SEEDS), "sha256": hashes,
            "control": lv.rel(lv.CONTROL_LEVEL),
            "full_grid_sources": {"data": lv.rel(lv.FULL_DATA) + "/p25-n10-m1601-s<seed>",
                                  "data-bm": lv.rel(lv.FULL_BM) + "/p25-n10-m1601-s<seed>"},
            "data_only": ("data-only: no deposited_rhs, no target error against deposited_rhs, "
                             "no recovery count and no thresholds.json value read or computed; "
                             "data/models.json read for model_id and stratum, candidates_gate.json "
                             "for 'order' only"),
            "pysr_roadrunner_absent": "pysr" not in sys.modules and "roadrunner" not in sys.modules}


def fmt(x, f="{:.3e}"):
    return "-" if x is None else f.format(x)


def table(summaries: list[dict], label: str, degrees=(2,), extra_cols=None) -> str:
    extra_cols = extra_cols or []
    head = [label, "rows/eq", "delta median", "delta q1", "delta q3", "delta max",
            "<=1e-3", "<=1e-2", "<=1e-1", "<=1"]
    for d in degrees:
        head += [f"deg{d} med cond", f"deg{d} med ratio", f"deg{d} min ratio", f"deg{d} rank-def"]
    head += [c[0] for c in extra_cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in summaries:
        dq = s["delta"]
        row = [str(s["value"]), "/".join(str(r) for r in s["rows_per_equation"]),
               fmt(dq.get("median")), fmt(dq.get("q1")), fmt(dq.get("q3")), fmt(dq.get("max"))]
        row += [f"{s['delta_count_le'][k]}/{s['pairs']}" for k in ("0.001", "0.01", "0.1", "1")]
        for d in degrees:
            ds = s["design"][f"deg{d}"]
            row += [fmt(ds["cond"].get("median")),
                    fmt(ds["sigma_min_ratio_to_control"].get("median")),
                    fmt(ds["sigma_min_ratio_to_control"].get("min")),
                    f"{ds['rank_deficient_pairs']}/{ds['sample_model_pairs']}"]
        row += [str(c[1](s)) for c in extra_cols]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def provenance_md(prov: dict) -> str:
    lines = ["## Provenance", "",
             f"- generated {prov['generated_at']}",
             f"- `data/verify_manifest.py` exit code {prov['verify_manifest_exit_code']}, "
             f"manifest_hash `{prov['manifest_hash']}`",
             f"- runs/perturb-c/models/ manifest exit code {prov['models_manifest_verify_exit_code']}, "
             f"manifest_hash `{prov['models_manifest_hash']}`",
             f"- root sample seeds {prov['root_seeds']}",
             f"- control `{prov['control']}`; full-grid sources `{prov['full_grid_sources']['data']}`, "
             f"`{prov['full_grid_sources']['data-bm']}`",
             f"- data-only: {prov['data_only']}",
             f"- pysr and roadrunner absent from sys.modules: {prov['pysr_roadrunner_absent']}",
             "- sha256:"]
    lines += [f"  - `{k}` `{v}`" for k, v in prov["sha256"].items()]
    return "\n".join(lines)


DEFINITIONS_MD = (
    "Definitions. Pairs are (sample, equation), 3 samples x 37 equations = 111. delta = "
    "||y_L - y_C|| / ||y_C|| over the level's retained rows of one (sample, equation), y_C = "
    "central_h1 on the full 1601-point control grid at the same times and replicates; quartiles "
    "over the defined pairs. Design: degree-2 monomials of the model's dynamic species with the "
    "constant column, columns scaled to unit 2-norm, on the level's retained rows; `med cond` is "
    "the median condition number over the 30 (sample, model) pairs, `ratio` = sigma_min / "
    "sigma_min(control design), `rank-def` counts (sample, model) pairs short of full column rank "
    "at tol = max(n_rows, n_cols) eps sigma_max.")


def write_outputs(out_dir: Path, pilot: dict, md: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot.json").write_text(json.dumps(_clean(pilot), indent=1) + "\n")
    (out_dir / "pilot.md").write_text(md)
    print(f"wrote {lv.rel(out_dir / 'pilot.json')} and pilot.md", flush=True)
