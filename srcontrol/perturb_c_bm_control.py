"""perturb-c: control samples, target error e and the screen-fit plan for the BioModels candidates.

    .venv/bin/python -m srcontrol.perturb_c_bm_control [--ranks 1 2 3 4 5 6 7 8]

Inputs: the raw candidate samples written by srcontrol.perturb_c_bm_synth
(runs/perturb-c/control/bm-screen/samples/p<P>-n10-m<M>-s<seed>/), the model records
(runs/perturb-c/models/candidates_gate.json models[<id>].models_json_record, gate-passed models
only) and the eight declared screen configurations (runs/perturb-c/control/baseline.json
configuration_order ranks 1-4 and extended_configuration_order ranks 5-8; row set as in each
control directory's level.json).

1. Control samples. For each configuration and root seed 80007-80009, exactly as
   srcontrol.perturb_c_control.generate_sample (not modified; that function reads data/models.json
   records and writes to <config>/data/): t and X are the raw sample arrays (first N replicates);
   dXdt = srcontrol.estimate central_h1 (second-order central difference at h = dt, one-sided
   second-order ends) formed on the full M-point grid of the sample's own times from t and X only
   (no finer grid is used); then the configuration's row-set slice (no_t0 t[1:], interior t[1:-1],
   no_t0_thin t[k::k], k = (M-1)/400). Written to
       runs/perturb-c/control/<config>/data-bm/s<seed>/<model_id>.npz, meta.json
   The existing 37-equation samples under <config>/data/ are not read or written.
2. Target error. e, FLOOR_L, TAU_L, share at the first retained time per (sample, equation) by
   srcontrol.perturb_c_target_error's definition (its imported sample_errors / _summary, i.e.
   srcontrol.perturb_target_error unchanged), applied to the candidate records; plus lag-1
   residual autocorrelation within a replicate and the first/last retained-time shares by
   srcontrol.estimate.residual_statistics. Written to
       runs/perturb-c/control/<config>/data-bm/target_error.json and .txt
3. Screen plan (runs/perturb-c/control/bm-screen/screen_plan.json): e-admission per configuration
   (every equation's median e over the three samples <= 0.05); pairs of e-admitted candidates that,
   with the six retained models and BIOMD0000000891 and 897, give 10 models and >= 12 saturating
   equations; per pair an upper bound on the pooled mass_action and saturating counts (the eight
   existing models' recovered pairs at that configuration from baseline.json rows[].recovered_pairs,
   plus every pair of the two candidates); the fit units (candidate, configuration) for one
   batch of fits: every e-admitted candidate in at least one pair whose upper bound exceeds both 0.75
   bars at that configuration, in rank order, 3 samples x 4 restarts, random_state j + 10r.

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, in every JSON written. Random seeds: root seed with every sample (and the raw
sample's per-model seed record). Script sha256 of every module used. Reads deposited_rhs only for
e. Imports neither
pysr nor roadrunner (asserted).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from srcontrol.estimate import (ESTIMATOR_RANDOMNESS, Estimator, deposited_column,
                                residual_statistics, specs)
from srcontrol.gap_report import verify_manifest
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.perturb_c_target_error import RULE as TE_RULE
from srcontrol.perturb_c_target_error import _summary, sample_errors, text_report
from srcontrol.recovery import MODELS_PATH, REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

CONTROL_DIR = REPO_ROOT / "runs" / "perturb-c" / "control"
BASELINE = CONTROL_DIR / "baseline.json"
GATE = REPO_ROOT / "runs" / "perturb-c" / "models" / "candidates_gate.json"
RAW = CONTROL_DIR / "bm-screen" / "samples"
PLAN = CONTROL_DIR / "bm-screen" / "screen_plan.json"
ROOT_SEEDS = (80007, 80008, 80009)
RETAINED = ("BIOMD0000000156", "BIOMD0000000229", "BIOMD0000000275", "BIOMD0000000292",
            "BIOMD0000000413", "BIOMD0000001023")
KEPT_B = ("BIOMD0000000891", "BIOMD0000000897")
E_BAR = 0.05
MIN_SAT = 12
BAR_FRACTION = 0.75
RESTARTS = 4
SPEC_ID = "central_h1"
TE_SHA_EXPECTED = "264aad3972e6bdbcc1ec5b5d69cc06ef4270c7a529ce7d26d275a7c5061392fd"
SCRIPT_FILES = ("srcontrol/perturb_c_bm_control.py", "srcontrol/perturb_c_bm_synth.py",
            "srcontrol/perturb_c_target_error.py", "srcontrol/perturb_target_error.py",
            "srcontrol/estimate.py", "srcontrol/perturb_c_control.py",
            "srcontrol/perturb_c_control_ext.py", "srcontrol/perturb_c_candidates_gate.py",
            "srcontrol/perturb_c_models_pin.py", "srcontrol/score.py", "srcontrol/recovery.py",
            "srcontrol/gap_report.py", "srcontrol/synth.py", "runs/g4/configs/c13.json")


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


def med(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else None


def row_slice(row_set: str, m: int) -> slice:
    if row_set == "no_t0_thin":
        if (m - 1) % 400:
            raise SystemExit(f"M - 1 = {m - 1} is not a multiple of 400")
        k = (m - 1) // 400
        return slice(k, None, k)
    return {"all": slice(None), "no_t0": slice(1, None), "interior": slice(1, -1)}[row_set]


def configurations(baseline: dict, ranks: list[int]) -> list[dict]:
    order = {c["rank"]: c for c in baseline["configuration_order"]}
    order.update({c["rank"]: c for c in baseline["extended_configuration_order"]["order"]})
    rows = {r["config"]: r for r in baseline["rows"]}
    out = []
    for rank in ranks:
        cfg = order[rank]
        cid = f"cd-p{cfg['P']}-n{cfg['N']}-m{cfg['M']}-{cfg['row_set']}"
        level = json.loads((CONTROL_DIR / cid / "level.json").read_text())
        if level["row_set"]["name"] != cfg["row_set"] or level["M"] != cfg["M"]:
            raise SystemExit(f"{cid}: level.json differs from baseline.json")
        out.append({"rank": rank, "config_id": cid, "P": cfg["P"], "N": cfg["N"], "M": cfg["M"],
                    "row_set": cfg["row_set"], "row_set_rule": level["row_set"],
                    "rows_per_equation": cfg["rows_per_equation"], "baseline_row": rows[cid]})
    return out


def generate(cfg: dict, seed: int, cands: list[dict], spec: dict, est: Estimator, vm: dict,
             mm: dict, hashes: dict, command: str) -> dict:
    p, n, m, row_set = cfg["P"], cfg["N"], cfg["M"], cfg["row_set"]
    src = RAW / f"p{p}-n10-m{m}-s{seed}"
    src_meta = json.loads((src / "meta.json").read_text())
    for key, want in (("P", float(p)), ("M", m), ("seed", seed),
                      ("manifest_hash", vm["manifest_hash"]),
                      ("models_manifest_hash", mm["manifest_hash"])):
        if src_meta.get(key) != want:
            raise SystemExit(f"{rel(src)}/meta.json {key} = {src_meta.get(key)!r}, expected {want!r}")
    out = CONTROL_DIR / cfg["config_id"] / "data-bm" / f"s{seed}"
    if (out / "meta.json").exists():
        raise SystemExit(f"{rel(out)}/meta.json exists; remove it to regenerate")
    out.mkdir(parents=True, exist_ok=True)
    sl = row_slice(row_set, m)
    models_meta = {}
    t_s = None
    for model in cands:
        mid = model["model_id"]
        with np.load(src / f"{mid}.npz") as z:
            t = np.asarray(z["t"], dtype=float)
            x_all = np.asarray(z["X"], dtype=float)
            species = [str(s) for s in z["species"]]
        if species != list(model["dynamic_species"]):
            raise SystemExit(f"{rel(src)}/{mid}: species differ from dynamic_species")
        rec = src_meta["models"][mid]
        if t.size != m or x_all.shape[0] != rec["replicates"] or rec["replicates"] < n:
            raise SystemExit(f"{rel(src)}/{mid}: shape {x_all.shape} / meta mismatch")
        x = x_all[:n]
        d_full = est.derivative(t, x)                        # full M-point grid, t and X only
        t_s, x_s, d_s = t[sl], x[:, sl, :], d_full[:, sl, :]
        np.savez(out / f"{mid}.npz", t=t_s, X=x_s, dXdt=d_s,
                 species=np.array(species, dtype=np.str_))
        with np.load(out / f"{mid}.npz") as z:
            t_w, x_w, d_w = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
        check = {"shape": list(x_w.shape), "rows_per_equation": int(x_w.shape[0] * x_w.shape[1]),
                 "t_identical_to_raw_slice": bool(np.array_equal(t_w, t[sl])),
                 "X_identical_to_raw_slice": bool(np.array_equal(x_w, x[:, sl, :])),
                 "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(d_w))),
                 "dXdt_max_abs": float(np.max(np.abs(d_w)))}
        if not (check["t_identical_to_raw_slice"] and check["X_identical_to_raw_slice"]
                and check["dXdt_nonfinite_entries"] == 0
                and check["rows_per_equation"] == cfg["rows_per_equation"]):
            raise SystemExit(f"{rel(out)}/{mid}: check failed {check}")
        record = {k: rec[k] for k in ("stop", "species", "species_units", "sbml_initial_values",
                                      "draws", "failures", "replicates", "shortfall", "draw_cap",
                                      "failure_reasons", "removed_initial_assignments_in_memory",
                                      "candidates_gate_order_index", "stratum", "seed",
                                      "sbml_path", "sbml_sha256")}
        record["replicates_used"] = n
        record["t_end"] = float(t[-1])
        record["derivation"] = (f"raw t and X (first {n} replicates); dXdt = {SPEC_ID} on the "
                                f"full {m}-point grid, then row set {row_set}")
        record["check"] = check
        models_meta[mid] = record
    meta = {
        "command": command, "seed": seed, "P": float(p), "N": n,
        "M": int(t_s.size), "M_source_grid": m,
        "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "config_id": cfg["config_id"],
        "row_set": {"name": row_set, **cfg["row_set_rule"], "times_per_replicate": int(t_s.size),
                    "rows_per_equation": cfg["rows_per_equation"],
                    "estimator_input_times": f"all {m} of the sample's own measurement times; the "
                                             "slice is applied to the estimator output"},
        "estimator": {"id": spec["id"], "family": spec["family"], "subfamily": spec["subfamily"],
                      "params": dict(spec["params"]), "module": "srcontrol/estimate.py",
                      "random_component": ESTIMATOR_RANDOMNESS},
        "source_sample": {"path": rel(src), "command": src_meta["command"],
                          "seed": src_meta["seed"], "P": src_meta["P"], "N": src_meta["N"],
                          "M": src_meta["M"], "source_sha256": src_meta["source_sha256"],
                          "seed_derivation": src_meta["seed_derivation"]},
        "roadrunner_version": src_meta.get("roadrunner_version"),
        "protocol": src_meta.get("protocol"),
        "model_records": "runs/perturb-c/models/candidates_gate.json models[<id>].models_json_record",
        "sha256": hashes,
        "model_ids": [c["model_id"] for c in cands],
        "npz_fields": {"t": "(M,)", "X": "(R, M, S)", "dXdt": "(R, M, S)", "species": "(S,)"},
        "models": models_meta,
    }
    write_json(out / "meta.json", meta)
    return {"path": rel(out), "seed": seed, "source": rel(src),
            "per_model": {mid: {k: models_meta[mid][k] for k in ("draws", "failures", "replicates")}
                          for mid in models_meta}}


def target_error(cfg: dict, samples: dict, cands: list[dict], vm: dict, mm: dict, hashes: dict,
                 command: str) -> dict:
    per_sample, all_rows = {}, []
    for key, s in samples.items():
        sdir = REPO_ROOT / s["path"]
        res = sample_errors(sdir, cands)
        by_id = {c["model_id"]: c for c in cands}
        for row in res["equations"]:
            model = by_id[row["model_id"]]
            with np.load(sdir / f"{row['model_id']}.npz") as z:
                x = np.asarray(z["X"], dtype=float)
                y_all = np.asarray(z["dXdt"], dtype=float)
                species = [str(v) for v in z["species"]]
            eq = next(e for e in model["equations"] if e["variable"] == row["variable"])
            y = y_all[..., species.index(row["variable"])]
            st = residual_statistics(y, deposited_column(model, eq, x, species))
            if st["e"] != row["e"] and abs(st["e"] - row["e"]) > 1e-12 * max(1.0, abs(row["e"])):
                raise SystemExit(f"{key} {row['model_id']}:{row['variable']}: e differs "
                                 f"{st['e']} vs {row['e']}")
            row["lag1"] = st["residual_lag1_autocorr"]
            row["share_first"] = st["residual_ss_share_t0"]
            row["share_last"] = st["residual_ss_share_tM"]
        res["seed"] = s["seed"]
        res["summary"] = _summary(res["equations"])
        per_sample[s["path"]] = res
        all_rows += res["equations"]
    per_eq = []
    for c in cands:
        for eq in c["equations"]:
            rs = [r for r in all_rows if r["model_id"] == c["model_id"]
                  and r["variable"] == eq["variable"]]
            per_eq.append({"model_id": c["model_id"], "variable": eq["variable"],
                           "kinetic_class": eq["kinetic_class"],
                           "e": [r["e"] for r in rs], "lag1": [r["lag1"] for r in rs],
                           "share_first": [r["share_first"] for r in rs],
                           "median_e": med(r["e"] for r in rs),
                           "median_lag1": med(r["lag1"] for r in rs),
                           "median_share_first": med(r["share_first"] for r in rs),
                           "median_share_last": med(r["share_last"] for r in rs),
                           "count_lag1_neg": sum(1 for r in rs if r["lag1"] is not None
                                                 and r["lag1"] < 0)})
    return {
        "command": command,
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "models_manifest_hash": mm["manifest_hash"],
        "models_manifest_verify_exit_code": mm["exit_code"],
        "axis": "control-bm-candidates", "level_name": cfg["config_id"] + "/data-bm",
        "level_dir": rel(CONTROL_DIR / cfg["config_id"] / "data-bm"),
        "estimator": SPEC_ID,
        "models": [c["model_id"] for c in cands],
        "models_source": ("runs/perturb-c/models/candidates_gate.json models_json_record of the "
                          "gate-passed models, in candidates_gate.json order"),
        "computed_by": ("srcontrol.perturb_c_target_error.sample_errors / _summary (i.e. "
                        "srcontrol.perturb_target_error, unchanged) on the candidate records; "
                        "lag1, share_first, share_last by srcontrol.estimate.residual_statistics "
                        "on the stored rows (within-replicate lag-1; first/last retained time)"),
        "rule": TE_RULE,
        "script_sha256": hashes,
        "summary": _summary(all_rows),
        "per_equation": per_eq,
        "samples": per_sample,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_c_bm_control")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_c_bm_control"]
                       + list(sys.argv[1:] if argv is None else argv))
    vm = verify_manifest()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}", flush=True)
    mm = verify_models_manifest()
    print(f"models manifest exit {mm['exit_code']} manifest_hash {mm['manifest_hash']}", flush=True)
    if vm["exit_code"] != 0 or mm["exit_code"] != 0:
        raise SystemExit("manifest verification failed")
    hashes = {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}
    if hashes["srcontrol/perturb_c_target_error.py"] != TE_SHA_EXPECTED:
        raise SystemExit("perturb_c_target_error.py sha256 differs from the frozen value")
    baseline_bytes = BASELINE.read_bytes()
    baseline = json.loads(baseline_bytes)
    gate_bytes = GATE.read_bytes()
    gate = json.loads(gate_bytes)
    cands = [gate["models"][m]["models_json_record"] for m in gate["order"] if m in gate["pass"]]
    all_models = {m["model_id"]: m for m in json.loads(MODELS_PATH.read_text())["models"]}
    spec = next(s for s in specs() if s["id"] == SPEC_ID)
    cfgs = configurations(baseline, args.ranks)

    eight = list(RETAINED) + list(KEPT_B)
    eight_eqs = {"mass_action": 0, "saturating": 0}
    cls = {}
    for mid in eight:
        for eq in all_models[mid]["equations"]:
            eight_eqs[eq["kinetic_class"]] += 1
            cls[f"{mid}:{eq['variable']}"] = eq["kinetic_class"]
    cand_eqs = {c["model_id"]: {"mass_action": sum(e["kinetic_class"] == "mass_action"
                                                   for e in c["equations"]),
                                "saturating": sum(e["kinetic_class"] == "saturating"
                                                  for e in c["equations"])} for c in cands}

    plan_configs, units = [], []
    for cfg in cfgs:
        cid = cfg["config_id"]
        est = Estimator(spec, np.linspace(0.0, 1.0, cfg["M"]))
        samples = {f"s{seed}": generate(cfg, seed, cands, spec, est, vm, mm, hashes, command)
                   for seed in ROOT_SEEDS}
        te = target_error(cfg, samples, cands, vm, mm, hashes, command)
        te_path = CONTROL_DIR / cid / "data-bm" / "target_error.json"
        write_json(te_path, te)
        try:
            te_path.with_suffix(".txt").write_text(text_report(te))
        except (KeyError, TypeError) as exc:
            print(f"{cid}: text_report skipped ({exc!r})", flush=True)
        print(f"wrote {rel(te_path)}", flush=True)

        table = {}
        for c in cands:
            rows = [r for r in te["per_equation"] if r["model_id"] == c["model_id"]]
            mx = max(r["median_e"] for r in rows)
            table[c["model_id"]] = {
                "e_admitted": all(r["median_e"] <= E_BAR for r in rows),
                "max_over_equations_median_e": mx,
                "equations": {r["variable"]: {"kinetic_class": r["kinetic_class"],
                                              "median_e": r["median_e"],
                                              "median_lag1": r["median_lag1"],
                                              "count_lag1_neg_of_3": r["count_lag1_neg"],
                                              "median_share_first": r["median_share_first"]}
                              for r in rows},
                "draws_failures_replicates": {k: s["per_model"][c["model_id"]]
                                              for k, s in samples.items()}}
        admitted = [c["model_id"] for c in cands if table[c["model_id"]]["e_admitted"]]

        row = cfg["baseline_row"]
        rec8 = {"mass_action": 0, "saturating": 0}
        per_model_rec = {mid: {"mass_action": 0, "saturating": 0} for mid in eight}
        for pair in row["recovered_pairs"]:
            _, mid, var = pair.split(":")
            if mid in eight:
                k = cls[f"{mid}:{var}"]
                rec8[k] += 1
                per_model_rec[mid][k] += 1
        pairs = []
        for a, b in itertools.combinations(admitted, 2):
            sat_eqs = eight_eqs["saturating"] + cand_eqs[a]["saturating"] + cand_eqs[b]["saturating"]
            ma_eqs = eight_eqs["mass_action"] + cand_eqs[a]["mass_action"] + cand_eqs[b]["mass_action"]
            if sat_eqs < MIN_SAT:
                continue
            ub_ma = rec8["mass_action"] + 3 * (cand_eqs[a]["mass_action"] + cand_eqs[b]["mass_action"])
            ub_sat = rec8["saturating"] + 3 * (cand_eqs[a]["saturating"] + cand_eqs[b]["saturating"])
            den_ma, den_sat = 3 * ma_eqs, 3 * sat_eqs
            pairs.append({"pair": [a, b], "models": 10, "equations": ma_eqs + sat_eqs,
                          "mass_action_equations": ma_eqs, "saturating_equations": sat_eqs,
                          "upper_bound": {"mass_action": ub_ma, "saturating": ub_sat},
                          "out_of": {"mass_action": den_ma, "saturating": den_sat},
                          "bar_count_needed_strictly_above": {
                              "mass_action": BAR_FRACTION * den_ma,
                              "saturating": BAR_FRACTION * den_sat},
                          "upper_bound_fraction": {"mass_action": ub_ma / den_ma,
                                                   "saturating": ub_sat / den_sat},
                          "can_reach_both_bars": (ub_ma > BAR_FRACTION * den_ma
                                                  and ub_sat > BAR_FRACTION * den_sat)})
        reaching = [p for p in pairs if p["can_reach_both_bars"]]
        unit_cands = [c["model_id"] for c in cands
                      if any(c["model_id"] in p["pair"] for p in reaching)]
        for mid in unit_cands:
            units.append({
                "unit": len(units), "rank": cfg["rank"], "config_id": cid, "model_id": mid,
                "equations": [f"{mid}:{e['variable']}" for e in gate["models"][mid]
                              ["models_json_record"]["equations"]],
                "n_equations": len(gate["models"][mid]["models_json_record"]["equations"]),
                "samples": [{"seed": seed, "path": samples[f"s{seed}"]["path"],
                             "npz": f"{samples[f's{seed}']['path']}/{mid}.npz",
                             "random_states": [(seed - 80000) + 10 * r for r in range(RESTARTS)]}
                            for seed in ROOT_SEEDS],
                "restarts": RESTARTS, "fits": 3 * RESTARTS,
                "random_state_rule": "j + 10 r, j = seed - 80000 (7, 8, 9), r = 0..3",
                "search": "runs/g4/configs/c13.json (unchanged)",
                "max_over_equations_median_e": table[mid]["max_over_equations_median_e"]})
        plan_configs.append({
            "rank": cfg["rank"], "config_id": cid, "P": cfg["P"], "N": cfg["N"], "M": cfg["M"],
            "row_set": cfg["row_set"], "rows_per_equation": cfg["rows_per_equation"],
            "target_error_json": rel(te_path), "target_error_sha256": sha256_file(te_path),
            "samples": {k: v["path"] for k, v in samples.items()},
            "e_admission": table, "e_admitted": admitted,
            "existing_eight_models": {
                "source": f"runs/perturb-c/control/baseline.json rows[config={cid}].recovered_pairs",
                "equations": eight_eqs, "recovered": rec8, "per_model_recovered": per_model_rec},
            "feasible_pairs": pairs, "feasible_pair_count": len(pairs),
            "pairs_reaching_both_bars_count": len(reaching),
            "max_upper_bound": ({"mass_action": max(p["upper_bound_fraction"]["mass_action"]
                                                    for p in pairs),
                                 "saturating": max(p["upper_bound_fraction"]["saturating"]
                                                   for p in pairs)} if pairs else None),
            "fit_unit_candidates": unit_cands})
        print(f"rank {cfg['rank']} {cid}: admitted {admitted}; feasible pairs {len(pairs)}; "
              f"reaching {len(reaching)}; units {unit_cands}", flush=True)

    mm_after = verify_models_manifest()
    if mm_after["manifest_hash"] != mm["manifest_hash"] or mm_after["exit_code"] != 0:
        raise SystemExit("models manifest changed during the run")
    plan = {
        "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command,
        "manifest_hash": vm["manifest_hash"], "verify_manifest_exit_code": vm["exit_code"],
        "models_manifest_hash": mm_after["manifest_hash"],
        "models_manifest_verify_exit_code": mm_after["exit_code"],
        "root_seeds": list(ROOT_SEEDS),
        "sha256": hashes,
        "inputs": {"baseline": {"path": rel(BASELINE),
                                "sha256": hashlib.sha256(baseline_bytes).hexdigest()},
                   "candidates_gate": {"path": rel(GATE),
                                       "sha256": hashlib.sha256(gate_bytes).hexdigest()},
                   "raw_samples": rel(RAW)},
        "candidates": [{"model_id": c["model_id"], "n_equations": len(c["equations"]),
                        "saturating": cand_eqs[c["model_id"]]["saturating"],
                        "mass_action": cand_eqs[c["model_id"]]["mass_action"],
                        "stop": c["stop"],
                        "node_count": {e["variable"]: e["node_count"] for e in c["equations"]},
                        "node_count_monic": {e["variable"]: e["node_count_monic"]
                                             for e in c["equations"]}} for c in cands],
        "rules": {
            "e_admission": "every equation's median e over s80007-s80009 <= 0.05 at the "
                           "configuration (e = ||y - f_dep(X)|| / ||y|| on the configuration's "
                           "row set, central_h1 target)",
            "pair_feasibility": ("two e-admitted candidates + the six retained stratum A models + "
                                 "BIOMD0000000891 + BIOMD0000000897 = 10 models with >= 12 "
                                 "saturating equations"),
            "upper_bound": ("recovered pairs of the eight existing models at the configuration "
                            "(baseline.json rows[].recovered_pairs, with output step, "
                            "rule-relative-k1) + 3 x each candidate equation, per kinetic class; "
                            "bar: count > 0.75 x 3 x equations of the class in the 10-model set"),
            "fit_units": ("(candidate, configuration) for every e-admitted candidate in at least "
                          "one feasible pair whose upper bound exceeds both bars at that "
                          "configuration; rank order, then candidates_gate.json order; 3 samples x "
                          "4 restarts, random_state j + 10r"),
            "recoverability_screen_node_bound": ("deposited skeleton of at most 30 nodes per "
                                                 "equation. node_count (the qualification count of "
                                                 "the candidate list, all <= 30) and "
                                                 "node_count_monic are listed per candidate for "
                                                 "information; neither is applied here"),
        },
        "configurations": plan_configs,
        "fit_units": units,
        "fit_unit_count": len(units),
        "fit_count": sum(u["fits"] for u in units),
    }
    write_json(PLAN, plan)
    print(f"wrote {rel(PLAN)}: {len(units)} fit units", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
