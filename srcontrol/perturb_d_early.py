"""perturb-d early-window generator and target-error pilot.

    .venv/bin/python -m srcontrol.perturb_d_early generate
        # data-provenance check; writes the
        # three configurations runs/perturb-d/early/<config>/{data,data-bm}/s<seed>/ and
        # <config>/level.json (roadrunner process; refuses if a level.json exists)
    .venv/bin/python -m srcontrol.perturb_d_early target-error
        # per configuration
        # <config>/target_error.json, <config>/data-bm/target_error.json and
        # <config>/target_error_structure.json by srcontrol.perturb_d_target_error.process_new_config
        # (imported unchanged; its SCREEN_ROOT is rebound to runs/perturb-d/early in this process)
    .venv/bin/python -m srcontrol.perturb_d_early pilot
        # runs/perturb-d/early/pilot.json and pilot.md

Early-window configuration (M, N), M in {51, 101, 201}, N = 4000 / (M - 1): m51-n80, m101-n40, m201-n20;
P = 25 (scale 1, d = 1). Per (root seed 80007/80008/80009, model):
srcontrol.perturb_c_level_int.integrate(spec, "p", 1.0, seed), imported unchanged, with that
module's N_C rebound to N in this process only (the file is not modified): draws
u = rng.uniform(-0.25, 0.25, size=S) from default_rng(child), child = SeedSequence(seed).spawn(20)[i]
for the i-th data/models.json model or SeedSequence(seed).spawn(27)[20 + i] for the i-th model in
candidates_gate.json order; x0 = base * (1 + u); integrates on numpy.linspace(0, stop, 1601) (the
control grid, dt_c = stop / 1600); a draw whose simulate raises RuntimeError is replaced by the next
draw of the same stream, capped at 10 x N draws. The configuration keeps the first M full-grid times
t_0, ..., t_{M-1} (window [0, (M - 1) dt_c]); dXdt = srcontrol.perturb_c_level.central_h1 on that
M-point grid (srcontrol.estimate central_operator(M): central difference at h = dt_c, one-sided
second-order ends), the call srcontrol.perturb_d_screen.build_config makes for the full-window screen; retained rows
1, ..., M - 1 (t_0 dropped; k = max(1, (M - 1)/400) = 1). Rows per equation N (M - 1) = 4000. The
target is formed from the configuration's own M times only; the generator
reads no deposited equation. Imports neither pysr nor a scorer.

Provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/ manifest
hash, in every meta.json, level.json and pilot.json. Random seeds: root seed,
draw-stream child per model, scale 1 (P = 25), PySR random_state none (no fit). Script sha256 of
this generator and of the modules it reuses (script_sha256_map): in every level.json and pilot.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_d_screen as ps          # imports perturb_c_level (asserts no roadrunner)

lv, li = ps.lv, ps.li
assert "pysr" not in sys.modules

MODULE = "srcontrol/perturb_d_early.py"
EARLY = ps.RUNS_D / "early"
PILOT_JSON = EARLY / "pilot.json"
PILOT_MD = EARLY / "pilot.md"
CONFIGS = ((51, 80), (101, 40), (201, 20))
ROWS_PER_EQ = 4000
D = 1
P = 25.0
M_FULL = ps.M_FULL
ROOT_SEEDS = ps.ROOT_SEEDS
PC_CONTROL = ps.REPO_ROOT / ps.PC_CONTROL
PC_M = ps.REPO_ROOT / "runs" / "perturb-c" / "m"
SCREEN_M101 = ps.SCREEN / "m101-n10-d1"
BM_MODELS = list(lv.MODELS_BM)
DATA_MODELS = list(lv.MODELS_DATA)
ADOPTED = set(DATA_MODELS) | set(BM_MODELS)

SCRIPT_EXTRA = {
    "srcontrol/perturb_d_screen.py": "generator helpers (manifests, provenance_record, seed_record, "
                                     "cmp_arrays), imported unchanged",
    "srcontrol/perturb_c_level_int.py": "integrate (draw stream, redraw rule, 1601 grid), "
                                        "imported unchanged, N_C rebound in-process",
    "srcontrol/perturb_c_level.py": "central_h1 (the screen's estimator call), imported unchanged",
    "srcontrol/estimate.py": "estimator module (central_operator, Estimator; residual_statistics)",
    "srcontrol/synth.py": "ModelSimulator",
    "srcontrol/perturb_c_candidates_gate.py": "CandidateSimulator",
    "srcontrol/perturb_c_synth.py": "draw stream definition (perturb-c)",
    "srcontrol/perturb_c_bm_synth.py": "draw stream definition (BioModels, perturb-c)",
    "srcontrol/perturb_d_target_error.py": "target-error module (process_new_config, "
                                           "add_data_structure, collect_pairs), imported unchanged",
    "srcontrol/perturb_c_target_error.py": "target-error module (compute_level)",
    "srcontrol/perturb_target_error.py": "target-error module (sample_errors, equation_error)",
    "srcontrol/perturb_c_bm_control.py": "target-error module (BIOMD0000001047/900)",
    "srcontrol/pooled_score.py": "scorer (not run by this module)",
    "srcontrol/perturb_c_bm_score.py": "scorer (not run by this module; candidate_models used)",
}


def config_name(m: int, n: int) -> str:
    return f"m{m}-n{n}"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def script_sha256_map() -> dict:
    files = {MODULE: "this generator / pilot module", **SCRIPT_EXTRA}
    return {f: ps.sha256_file(ps.REPO_ROOT / f) for f in files}


# ---------------------------------------------------------------------------------------------
# Generation (roadrunner process)
# ---------------------------------------------------------------------------------------------


def early_arrays(t: np.ndarray, X: np.ndarray, m: int) -> dict:
    """First m full-grid times; central_h1 on that m-point grid; retained rows 1, ..., m - 1."""
    t_m, x_m = t[:m], X[:, :m, :]
    dx = lv.central_h1(t_m, x_m)
    return {"t": t_m[1:], "X": x_m[:, 1:, :], "dXdt": dx[:, 1:, :]}


def model_record(rec: dict, spec: dict, m: int, n: int, check: dict) -> dict:
    r = dict(rec)
    r.update({"model_id": spec["model_id"], "subdir": ps.group(spec), "kind": spec["kind"],
              "draw_stream": ps.seed_record(spec, rec["seed"]["root"], D),
              "within_draw_cap": rec["draws"] <= li.DRAW_CAP_FACTOR * n,
              "replicates_used": int(rec["replicates"]),
              "t_end_window": None, "check": check,
              "derivation": (f"integrated on numpy.linspace(0, stop, {M_FULL}); first {m} times "
                             f"t_0, ..., t_{m - 1}; central_h1 on that {m}-point grid; retained "
                             f"rows 1, ..., {m - 1}")})
    if spec["kind"] == "biomodels":
        r["candidates_gate_order_index"] = spec["child_index"] - li.BM_BASE
    return r


def generate(command: str) -> None:
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    for m, n in CONFIGS:
        if (EARLY / config_name(m, n) / "level.json").exists():
            raise SystemExit(f"{config_name(m, n)}/level.json exists; remove it to regenerate")
        if n * (m - 1) != ROWS_PER_EQ:
            raise SystemExit("N (M - 1) differs from 4000")
    hashes = script_sha256_map()
    specs = li.model_specs()
    strata, _ = ps.model_tables()
    n_orig = li.N_C
    for m, n in CONFIGS:
        name = config_name(m, n)
        cdir = EARLY / name
        li.N_C = n                    # this process only; srcontrol/perturb_c_level_int.py unchanged
        samples = {"data": {}, "data-bm": {}}
        models_public, eq_list, failures = [], [], []
        t_start = time.time()
        for seed in ROOT_SEEDS:
            recs = {"data": {}, "data-bm": {}}
            for grp in ("data", "data-bm"):
                out = cdir / grp / f"s{seed}"
                if (out / "meta.json").exists():
                    raise SystemExit(f"{ps.rel(out)}/meta.json exists")
                out.mkdir(parents=True, exist_ok=True)
            species_by = {}
            for spec in specs:
                mid, grp = spec["model_id"], ps.group(spec)
                out = cdir / grp / f"s{seed}"
                rec, t, X, species = li.integrate(spec, "p", float(D), seed)
                if t.size != M_FULL or not np.array_equal(
                        t, np.linspace(0.0, float(spec["record"]["stop"]), M_FULL)):
                    raise SystemExit(f"{mid}: time grid differs from linspace(0, stop, 1601)")
                if rec["draw_cap"] != li.DRAW_CAP_FACTOR * n:
                    raise SystemExit(f"{mid}: draw cap {rec['draw_cap']} differs from 10 x {n}")
                if rec["replicates"] < n:
                    raise SystemExit(f"FC3: {name} s{seed} {mid} short of N = {n}: draws "
                                     f"{rec['draws']} failures {rec['failures']} replicates "
                                     f"{rec['replicates']}")
                c = early_arrays(t, X, m)
                np.savez(out / f"{mid}.npz", t=c["t"], X=c["X"], dXdt=c["dXdt"],
                         species=np.array(species, dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    d_w = np.array(z["dXdt"])
                    check = {"shape": list(z["X"].shape),
                             "rows_per_equation": int(z["X"].shape[0] * z["X"].shape[1]),
                             "t_identical": bool(np.array_equal(z["t"], c["t"])),
                             "X_identical": bool(np.array_equal(z["X"], c["X"])),
                             "dXdt_identical": bool(np.array_equal(d_w, c["dXdt"])),
                             "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                             "dXdt_max_abs": float(np.nanmax(np.abs(d_w)))}
                if not (check["t_identical"] and check["X_identical"] and check["dXdt_identical"]
                        and check["dXdt_nonfinite_entries"] == 0
                        and check["shape"] == [n, m - 1, len(species)]
                        and check["rows_per_equation"] == ROWS_PER_EQ):
                    raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
                r = model_record(rec, spec, m, n, check)
                r["t_end_window"] = float(t[m - 1])
                recs[grp][mid] = r
                species_by[mid] = species
                if rec["failures"]:
                    failures.append({"seed": seed, "model_id": mid, "draws": rec["draws"],
                                     "failures": rec["failures"], "replicates": rec["replicates"],
                                     "failed_draw_indices": rec["failed_draw_indices"],
                                     "failure_reasons": rec["failure_reasons"]})
                print(f"{name} s{seed} {mid}: draws {rec['draws']} failures {rec['failures']} "
                      f"replicates {rec['replicates']}", flush=True)
                if seed == ROOT_SEEDS[0]:
                    models_public.append({"model_id": mid, "stratum": strata.get(mid, "BioModels"),
                                          "dynamic_species": species,
                                          "equations": len(species), "group": grp})
                    eq_list += [f"{mid}:{s}" for s in species]
                del X
            for grp, mids in (("data", DATA_MODELS), ("data-bm", BM_MODELS)):
                out = cdir / grp / f"s{seed}"
                meta = {
                    "command": command, "seed": seed, "P": P,
                    "N": n, "M": m - 1, "M_source_grid": m, "d": D, "scale": 1.0,
                    **ps.provenance_record(vm, mm),
                    "config_id": name,
                    "window": {"rule": f"first {m} times t_0, ..., t_{m - 1} of "
                                       f"numpy.linspace(0, stop, {M_FULL}); window "
                                       f"[0, {m - 1} dt_c], dt_c = stop / {M_FULL - 1}",
                               "full_grid_indices": f"0, 1, ..., {m - 1}"},
                    "row_set": {"name": "early_no_t0",
                                "rule": f"window-grid time indices 1, ..., {m - 1} (t_0 dropped; "
                                        f"k = max(1, (M - 1)/400) = 1)",
                                "slice": {"t": "t_M[1:]", "X": "X_M[:, 1:]",
                                          "dXdt": "dXdt_M[:, 1:]"},
                                "times_per_replicate": m - 1, "rows_per_equation": n * (m - 1)},
                    "estimator": {**lv.level_estimator("m", m),
                                  "grid": f"the {m}-point early-window grid of the sample's own "
                                          "times (full-grid indices 0..M-1); the row-set slice is "
                                          "applied to its output",
                                  "call": "srcontrol.perturb_c_level.central_h1(t_M, X_M)"},
                    "roadrunner_version": sys.modules["roadrunner"].__version__,
                    "numpy_version": np.__version__,
                    "seed_derivation": ps.SEED_DERIVATION,
                    "protocol": {
                        "initial_conditions": "SBML initial value * (1 + u), u ~ U(-0.25, 0.25) per "
                                              "species per draw",
                        "times": f"numpy.linspace(0, stop, {M_FULL}), first {m} kept",
                        "replicates": f"the first {n} kept draws",
                        "draw_cap": f"10 x N = {10 * n} draws per model per sample",
                        "failure": "any RuntimeError from simulate is a failed draw, replaced by "
                                   "the next draw of the same stream",
                        "targets": "central_h1 estimate from the configuration's own t and X only; "
                                   "roadrunner rates not computed"},
                    "sha256": hashes,
                    "npz_fields": {"t": f"({m - 1},)", "X": f"(R, {m - 1}, S)",
                                   "dXdt": f"(R, {m - 1}, S)", "species": "(S,)"},
                    "axis": "early", "level_name": name, "value": {"M": m, "N": n, "P": P},
                    "reference_control_sample": f"{ps.PC_CONTROL}/{grp}/s{seed}",
                    "model_ids": list(mids), "models": {mid: recs[grp][mid] for mid in mids},
                }
                ps.write_json(out / "meta.json", meta)
                samples[grp][f"s{seed}"] = {
                    "path": ps.rel(out), "seed": seed,
                    "source": "integrated by srcontrol.perturb_c_level_int.integrate (N_C = "
                              f"{n}); no full-grid sample is stored",
                    "per_model": {mid: {k: recs[grp][mid][k] for k in (
                        "draws", "failures", "replicates", "kept_draw_indices",
                        "failed_draw_indices")} for mid in mids}}
        level = {
            "axis": "early", "level_name": name, "config_id": name,
            "value": {"M": m, "N": n, "P": P}, "control_value": {"M": M_FULL, "N": 10, "P": P},
            "control": ps.PC_CONTROL,
            "control_note": "perturb-d has no control yet; the reference is perturb-c's control",
            "P": P, "d": D, "scale": 1.0, "N": n, "M": m,
            "window": f"[0, {m - 1} dt_c], first {m} times of the control's 1601-point grid",
            "row_set": {"name": "early_no_t0", "rule": f"rows 1, ..., {m - 1} of the {m}-point "
                        "window grid (t_0 dropped)"},
            "times_per_replicate": m - 1, "rows_per_equation": n * (m - 1),
            "estimator": {**lv.level_estimator("m", m),
                          "grid": f"the {m}-point early-window grid of the sample's own times"},
            "model_list": DATA_MODELS + BM_MODELS, "models": models_public,
            "equations": len(eq_list), "equation_list": eq_list,
            "root_seeds": list(ROOT_SEEDS),
            "seed_record": {s["model_id"]: {**ps.seed_record(s, 0, D),
                                            "root_seed": list(ROOT_SEEDS)} for s in specs},
            "samples": samples["data"], "samples_bm": samples["data-bm"],
            "samples_note": ("samples: the data/models.json models; samples_bm: BIOMD0000001047, "
                             "BIOMD0000000900; per_model draws = draws consumed, failures = failed "
                             "draws, kept_draw_indices in replicate order"),
            "models_with_failures": failures,
            **ps.provenance_record(vm, mm), "sha256": hashes,
            "command": command, "wall_s": round(time.time() - t_start, 2),
        }
        ps.write_json(cdir / "level.json", level)
        print(f"wrote {ps.rel(cdir / 'level.json')} ({len(eq_list)} equations)", flush=True)
    li.N_C = n_orig
    mm_after = li.verify_models_manifest()
    if mm_after["exit_code"] != 0 or mm_after["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("models manifest changed or failed during generation")
    if script_sha256_map() != hashes:
        raise SystemExit("a module sha256 changed during generation")


# ---------------------------------------------------------------------------------------------
# Target error (no roadrunner)
# ---------------------------------------------------------------------------------------------


def target_error(command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    import srcontrol.perturb_d_target_error as te        # no pysr, no roadrunner
    current = te.sha256_map()
    vm, mm = te.verify_manifests()
    hashes = dict(current)
    hashes[MODULE] = ps.sha256_file(ps.REPO_ROOT / MODULE)
    te.SCREEN_ROOT = EARLY                 # this process only; perturb_d_target_error.py unchanged
    for m, n in CONFIGS:
        name = config_name(m, n)
        pooled = te.process_new_config(name, vm, mm, hashes, command)
        for p in (EARLY / name / "target_error.json", EARLY / name / "data-bm" / "target_error.json",
                  EARLY / name / "target_error_structure.json"):
            d = json.loads(p.read_text())
            d["models_manifest_hash"] = mm["manifest_hash"]
            ps.write_json(p, d)
        print(f"{name}: median e {pooled['median_e']:.3e} e<=0.05 {pooled['count_e_le_0.05']}/"
              f"{pooled['n']} lag1<0 {pooled['count_lag1_neg']}/{pooled['count_lag1_available']} "
              f"median share first {pooled['median_share_first']:.3e}", flush=True)
    vm2, mm2 = te.verify_manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")


# ---------------------------------------------------------------------------------------------
# Pilot (no roadrunner)
# ---------------------------------------------------------------------------------------------


def _seed_of(key: str, sample: dict) -> int:
    s = sample.get("seed")
    return int(s) if s is not None else int(Path(key).name[1:])


def te_rows(te_path: Path, bm_path: Path, add_structure: bool) -> dict:
    """{(seed, model_id, variable): row} over the 10-model set; data rows get lag1 /
    share_first / share_last from srcontrol.perturb_d_target_error.add_data_structure when absent."""
    import srcontrol.perturb_d_target_error as te
    out = {}
    for path, is_data in ((te_path, True), (bm_path, False)):
        doc = json.loads(path.read_text())
        doc["samples"] = {k: {**s, "equations": [r for r in s["equations"]
                                                 if r["model_id"] in ADOPTED]}
                          for k, s in doc["samples"].items()}
        doc["models"] = [mm for mm in doc["models"] if mm in ADOPTED]
        if is_data and add_structure:
            te.add_data_structure(doc)        # reads the stored npz in place; checks e
        for k, s in doc["samples"].items():
            for r in s["equations"]:
                out[(_seed_of(k, s), r["model_id"], r["variable"])] = r
    return out


def pair_record(r: dict) -> dict:
    return {"e": float(r["e"]), "L_dep": float(r["L_dep"]), "FLOOR_L": float(r["FLOOR_L"]),
            "TAU_L": float(r["TAU_L"]), "lag1": r.get("lag1"),
            "share_first": r.get("share_first"), "share_last": r.get("share_last"),
            "rows": r.get("rows")}


def class_summary(rows: dict, ctrl: dict, keys: list, times_per_rep: int) -> dict:
    e = np.array([rows[k]["e"] for k in keys])
    ec = np.array([ctrl[k]["e"] for k in keys])
    lag = [rows[k]["lag1"] for k in keys]
    sf = [rows[k]["share_first"] for k in keys if rows[k]["share_first"] is not None]
    sl = [rows[k]["share_last"] for k in keys if rows[k]["share_last"] is not None]
    med_sf = float(np.median(sf)) if sf else None
    return {"pairs": len(keys), "median_e": float(np.median(e)),
            "median_e_over_e_control": float(np.median(e / ec)),
            "count_e_le_e_control": int(np.sum(e <= ec)),
            "count_e_le_0.05": int(np.sum(e <= 0.05)),
            "count_lag1_neg": int(sum(1 for v in lag if v is not None and v < 0)),
            "count_lag1_available": int(sum(1 for v in lag if v is not None)),
            "median_share_first": med_sf, "median_share_last": float(np.median(sl)) if sl else None,
            "even_spread_reference": 1.0 / times_per_rep,
            "median_share_first_over_even_spread": (med_sf * times_per_rep
                                                    if med_sf is not None else None),
            "median_L_dep": float(np.median([rows[k]["L_dep"] for k in keys]))}


def pilot(command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    vm, mm = ps.manifests()
    ctrl_raw = te_rows(PC_CONTROL / "target_error.json",
                       PC_CONTROL / "data-bm" / "target_error.json", True)
    keys = sorted(ctrl_raw)
    if len(keys) != 111:
        raise SystemExit(f"control has {len(keys)} pairs, expected 111")
    cls = {k: ctrl_raw[k]["kinetic_class"] for k in keys}
    groups = {c: [k for k in keys if cls[k] == c] for c in ("mass_action", "saturating")}
    if len(groups["mass_action"]) != 69 or len(groups["saturating"]) != 42:
        raise SystemExit(f"class counts {[len(v) for v in groups.values()]} differ from 69/42")
    ctrl = {k: pair_record(ctrl_raw[k]) for k in keys}

    entries = []    # (id, kind, path, times_per_replicate, rows dict, source note)
    for m, n in CONFIGS:
        name = config_name(m, n)
        raw = te_rows(EARLY / name / "target_error.json",
                      EARLY / name / "data-bm" / "target_error.json", False)
        entries.append((name, "early-window", ps.rel(EARLY / name), m - 1, raw,
                        f"{ps.rel(EARLY / name)}/target_error.json, data-bm/target_error.json"))
    # full-window m101-n10-d1: perturb-c m101 files, structure from the stored target-error file
    raw101 = te_rows(PC_M / "m101" / "target_error.json",
                     PC_M / "m101" / "data-bm" / "target_error.json", False)
    st = json.loads((SCREEN_M101 / "target_error_structure.json").read_text())
    st_by = {(p["seed"], p["model_id"], p["variable"]): p for p in st["per_pair"]}
    for k, r in raw101.items():
        p = st_by[k]
        if float(p["e"]) != float(r["e"]):
            raise SystemExit(f"m101-n10-d1 {k}: structure e differs from target_error.json")
        r.setdefault("lag1", p["residual_lag1_autocorr"])
        r.setdefault("share_first", p["residual_ss_share_t0"])
        r.setdefault("share_last", p["residual_ss_share_tM"])
    entries.append(("m101-n10-d1", "reference (screen, full window)", ps.rel(SCREEN_M101), 100,
                    raw101, "runs/perturb-c/m/m101/target_error.json, data-bm/target_error.json; "
                            "lag1 / shares from runs/perturb-d/screen/m101-n10-d1/"
                            "target_error_structure.json"))
    raw201 = te_rows(PC_M / "m201" / "target_error.json",
                     PC_M / "m201" / "data-bm" / "target_error.json", True)
    entries.append(("perturb-c m201", "reference (perturb-c m axis, full window)",
                    ps.rel(PC_M / "m201"), 200, raw201,
                    "runs/perturb-c/m/m201/target_error.json, data-bm/target_error.json; data lag1 / "
                    "shares computed by srcontrol.perturb_d_target_error.add_data_structure"))

    configs_out, summary = [], {}
    ctrl_sum = {c: class_summary(ctrl, ctrl, groups[c], 400) for c in groups}
    summary["control"] = ctrl_sum
    for cid, kind, path, tpr, raw, src in entries:
        if sorted(raw) != keys:
            raise SystemExit(f"{cid}: pair set differs from the control's")
        rows = {k: pair_record(raw[k]) for k in keys}
        s = {c: class_summary(rows, ctrl, groups[c], tpr) for c in groups}
        summary[cid] = s
        per_pair = [{"seed": k[0], "model_id": k[1], "variable": k[2], "kinetic_class": cls[k],
                     **rows[k], "e_over_e_control": rows[k]["e"] / ctrl[k]["e"]} for k in keys]
        configs_out.append({"config_id": cid, "kind": kind, "path": path, "source": src,
                            "times_per_replicate": tpr,
                            "rows_per_equation": sorted({r["rows"] for r in per_pair
                                                         if r["rows"] is not None}),
                            "summary": s, "per_pair": per_pair})
    draws = []
    for m, n in CONFIGS:
        level = json.loads((EARLY / config_name(m, n) / "level.json").read_text())
        for f in level["models_with_failures"]:
            draws.append({"config": config_name(m, n), "N": n, "draw_cap": 10 * n,
                          **{k: f[k] for k in ("seed", "model_id", "draws", "failures",
                                               "replicates")}})
    doc = {
        "command": command, "stage": "a (no fit, no scoring)",
        "control": {"config_id": "cd-p25-n10-m1601-no_t0_thin", "path": ps.PC_CONTROL,
                    "times_per_replicate": 400, "rows_per_equation": 4000,
                    "structure_source": "data rows: srcontrol.perturb_d_target_error."
                                        "add_data_structure on the control npz (read in place); "
                                        "data-bm rows: stored lag1 / share_first / share_last",
                    "per_pair": [{"seed": k[0], "model_id": k[1], "variable": k[2],
                                  "kinetic_class": cls[k], **ctrl[k]} for k in keys]},
        "rules": {
            "pairs": "111 (sample, equation) pairs of the 10 adopted models over s80007-s80009, "
                     "matched by (seed, model_id, variable)",
            "median_e_over_e_control": "median over pairs of e / e_control",
            "count_e_le_e_control": "pairs with e <= e_control",
            "even_spread_reference": "1 / (retained times per replicate) = 1 / (M - 1); control "
                                     "1/400",
            "share_first/share_last": "srcontrol.estimate.residual_statistics residual_ss_share_t0 "
                                      "/ residual_ss_share_tM (first / last retained time)"},
        "summary": summary, "configurations": configs_out,
        "models_with_failures": draws,
        **ps.provenance_record(vm, mm), "sha256": script_sha256_map(),
    }
    ps.write_json(PILOT_JSON, doc)

    def fmt(x, p=3):
        return "n/a" if x is None else f"{x:.{p}e}"
    lines = ["# Early-window target-error pilot", "",
             f"Command: `{command}`. No fit, no scoring. Data provenance: data/ manifest_hash "
             f"`{vm['manifest_hash']}` (exit {vm['exit_code']}); runs/perturb-c/models/ "
             f"`{mm['manifest_hash']}`.", "",
             "Per class: median e, median e/e_control over pairs, pairs with e <= e_control, pairs "
             "with lag-1 < 0, median first-time share and its ratio to 1/(M - 1).", ""]
    for c, total in (("saturating", 42), ("mass_action", 69)):
        lines += [f"## {c} ({total} pairs)", "",
                  "| configuration | rows/eq | median e | median e/e_c | e <= e_c | lag-1 < 0 | "
                  "median share first | 1/(M-1) | ratio |", "|---|---|---|---|---|---|---|---|---|"]
        s = ctrl_sum[c]
        lines.append(f"| control (M 1601, N 10) | 4000 | {fmt(s['median_e'])} | 1 | {total} | "
                     f"{s['count_lag1_neg']} | {fmt(s['median_share_first'])} | "
                     f"{fmt(s['even_spread_reference'])} | "
                     f"{s['median_share_first_over_even_spread']:.3g} |")
        for co in configs_out:
            s = co["summary"][c]
            lines.append(f"| {co['config_id']} | {','.join(map(str, co['rows_per_equation']))} | "
                         f"{fmt(s['median_e'])} | {s['median_e_over_e_control']:.3g} | "
                         f"{s['count_e_le_e_control']} | {s['count_lag1_neg']} | "
                         f"{fmt(s['median_share_first'])} | {fmt(s['even_spread_reference'])} | "
                         f"{s['median_share_first_over_even_spread']:.3g} |")
        lines.append("")
    lines += ["## Draws, failures, replicates (models with a failure)", "",
              "| configuration | seed | model | draws | failures | replicates | cap |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {d['config']} | {d['seed']} | {d['model_id']} | {d['draws']} | {d['failures']} | "
              f"{d['replicates']} | {d['draw_cap']} |" for d in draws]
    lines += ["", "Every other (configuration, seed, model): failures 0, draws = replicates = N.", "",
              f"Per-pair values (e, L_dep, FLOOR_L, TAU_L, lag-1, first/last share, kinetic class, "
              f"e/e_control) for the 3 configurations, m101-n10-d1, perturb-c m201 and the control: "
              f"`{ps.rel(PILOT_JSON)}`.", ""]
    PILOT_MD.write_text("\n".join(lines))
    print(f"wrote {ps.rel(PILOT_JSON)}, {ps.rel(PILOT_MD)}", flush=True)
    for cid, s in summary.items():
        print(cid, {c: {k: s[c][k] for k in ("median_e", "median_e_over_e_control",
                                             "count_e_le_e_control", "count_lag1_neg",
                                             "median_share_first_over_even_spread")}
                    for c in s}, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_early", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("generate", "target-error", "pilot"):
        sub.add_parser(c)
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_early"]
                       + list(sys.argv[1:] if argv is None else argv))
    {"generate": generate, "target-error": target_error, "pilot": pilot}[args.cmd](command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
