"""perturb-d weak-form no-fit pilot.

    .venv/bin/python -m srcontrol.perturb_d_weak_pilot
        # data-provenance checks; then per (M, H)
        # runs/perturb-d/weak/m<M>-n<N>-h<H>/sample.json (index reference, no copy), then
        # runs/perturb-d/weak/pilot.json and pilot.md

For M in {51, 101} (N = 80, 40) and H in {3, 5, 8}: the weak-form sample is the first N replicates of
runs/perturb-d/screen/m<M>-n100-d1/{data,data-bm}/s<seed> (read in place, index reference). For
each of the 111 (sample, equation) pairs: weak-form y, e_w, L_dep and the structure
statistics over the centers (srcontrol.perturb_d_weak.equation_weak_error), beside perturb-c's
control central-difference e (runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin/
target_error.json, data-bm/target_error.json), the ratio e_w / e_control, and the screen
central-difference e and structure at the same M (runs/perturb-d/screen/m<M>-n100-d1/
target_error.json, data-bm/target_error.json, target_error_structure.json).

Selection and gate (fixed before the pilot): per M the H with the smallest median
e_w / e_control over the 42 saturating pairs (ties to the smaller H); M is carried to fitting
only if that median is <= 2.

Imports neither pysr nor roadrunner. Reads deposited_rhs only for e_w, L_dep and the structure
statistics.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import srcontrol.perturb_d_weak as w
from srcontrol.gap_report import verify_manifest
from srcontrol.perturb_c_models_pin import verify as verify_models_manifest
from srcontrol.recovery import REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

PILOT_JSON = w.WEAK_ROOT / "pilot.json"
PILOT_MD = w.WEAK_ROOT / "pilot.md"
PC_CONTROL = REPO_ROOT / "runs" / "perturb-c" / "control" / "cd-p25-n10-m1601-no_t0_thin"
EXPECTED_MANIFEST = "593e745c4bed98659ea0a8b84efa70644ce796f19121e8d8102f99f5fa5668f4"
EXPECTED_MODELS_MANIFEST = "92c9a97d63fc5dfda553eadc37b3fb2d259dcfbdc61c8f60ece31eefb2590017"
GATE = 2.0
FACTOR = 3.0
ADOPTED = set(w.DATA_MODEL_IDS) | set(w.BM_MODEL_IDS)
COMMAND = ".venv/bin/python -m srcontrol.perturb_d_weak_pilot"

SCRIPT_MODULES = {
    "srcontrol/perturb_d_weak.py": "weak-form module (weights, target, filter, e_w, objective)",
    "srcontrol/perturb_d_weak_pilot.py": "this pilot script",
    "srcontrol/estimate.py": ("target-error helpers deposited_column (f_dep evaluation, the "
                              "lambdify of srcontrol.perturb_target_error.equation_error) and "
                              "residual_statistics (residual structure), imported unchanged"),
    "srcontrol/perturb_c_target_error.py": ("perturb-c target-error module; its evaluation of "
                                            "f_dep is the one reused (via estimate."
                                            "deposited_column); its outputs are read for e_control"),
    "srcontrol/perturb_target_error.py": ("equation_error, the f_dep evaluation that "
                                          "deposited_column reproduces; not imported"),
    "srcontrol/perturb_c_bm_score.py": "candidate_models (BIOMD0000001047/900 records), unchanged",
    "srcontrol/recovery.py": "parse, symbol_table, MODELS_PATH, REPO_ROOT, unchanged",
    "srcontrol/gap_report.py": "verify_manifest, unchanged",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest verify, unchanged",
    "srcontrol/score.py": "_clean, unchanged",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2) + "\n")


def data_provenance() -> tuple[dict, dict]:
    vm = verify_manifest()
    mm = verify_models_manifest()
    if vm["exit_code"] != 0 or vm["manifest_hash"] != EXPECTED_MANIFEST:
        raise SystemExit(f"data/verify_manifest.py: {vm}")
    if mm["exit_code"] != 0 or mm["manifest_hash"] != EXPECTED_MODELS_MANIFEST:
        raise SystemExit(f"runs/perturb-c/models/ manifest: {mm}")
    return vm, mm


def provenance_record(vm: dict, mm: dict) -> dict:
    return {"manifest_hash": vm["manifest_hash"],
            "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
            "models_manifest_hash": mm["manifest_hash"],
            "models_manifest_verify_exit_code": mm["exit_code"]}


# ---------------------------------------------------------------------------------------------
# Reference files
# ---------------------------------------------------------------------------------------------


def te_rows(paths: list[Path]) -> dict:
    """{(seed, model_id, variable): row} over the 10-model set from target_error.json files."""
    out = {}
    for path in paths:
        doc = json.loads(path.read_text())
        for key, s in doc["samples"].items():
            seed = int(s["seed"]) if s.get("seed") is not None else int(Path(key).name[1:])
            for r in s["equations"]:
                if r["model_id"] in ADOPTED:
                    out[(seed, r["model_id"], r["variable"])] = r
    return out


def screen_structure(m: int) -> dict:
    doc = json.loads((w.screen_dir(m) / "target_error_structure.json").read_text())
    return {(int(p["seed"]), p["model_id"], p["variable"]): p for p in doc["per_pair"]}, doc


# ---------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------


def med(vals) -> "float | None":
    v = [float(x) for x in vals if x is not None]
    return float(np.median(v)) if v else None


def summary(rows: list[dict], m: int, h: int) -> dict:
    c = w.n_centers(m, h)
    sf = [r["share_first_center"] for r in rows]
    msf = med(sf)
    return {
        "pairs": len(rows),
        "median_e_w": med(r["e_w"] for r in rows),
        "median_e_w_over_e_control": med(r["ratio_e_w_over_e_control"] for r in rows),
        "median_e_cd": med(r["e_cd"] for r in rows),
        "median_e_cd_over_e_control": med(r["e_cd"] / r["e_control"] for r in rows),
        "median_e_control": med(r["e_control"] for r in rows),
        "count_e_w_le_0.05": int(sum(r["e_w"] <= 0.05 for r in rows)),
        "count_e_w_le_e_control": int(sum(r["e_w"] <= r["e_control"] for r in rows)),
        "median_L_dep": med(r["L_dep"] for r in rows),
        "median_share_first_center": msf,
        "median_share_last_center": med(r["share_last_center"] for r in rows),
        "even_spread_reference": 1.0 / c,
        "even_spread_reference_rule": "1 / (M - 2H) centers per replicate",
        "median_share_first_over_even_spread": msf * c if msf is not None else None,
        "median_lag1": med(r["lag1"] for r in rows),
        "count_lag1_neg": int(sum(1 for r in rows if r["lag1"] is not None and r["lag1"] < 0)),
        "count_lag1_available": int(sum(1 for r in rows if r["lag1"] is not None)),
    }


def cd_summary(rows: list[dict], m: int) -> dict:
    sf = [r["cd_share_first"] for r in rows]
    msf = med(sf)
    return {
        "pairs": len(rows),
        "median_e": med(r["e_cd"] for r in rows),
        "count_e_le_0.05": int(sum(r["e_cd"] <= 0.05 for r in rows)),
        "median_share_first": msf,
        "median_share_last": med(r["cd_share_last"] for r in rows),
        "even_spread_reference": 1.0 / (m - 1),
        "median_share_first_over_even_spread": msf * (m - 1) if msf is not None else None,
        "median_lag1": med(r["cd_lag1"] for r in rows),
        "count_lag1_neg": int(sum(1 for r in rows if r["cd_lag1"] is not None
                                  and r["cd_lag1"] < 0)),
    }


def compare(weak_stats: dict, screen: dict) -> list[dict]:
    """Weak-form statistic against the central-difference statistic at the same M; flag a factor of 3
    or more (ratio >= 3 or <= 1/3), or a sign change for lag-1."""
    pairs = [("median_e_w", "median_e"), ("count_e_w_le_0.05", "count_e_le_0.05"),
             ("median_share_first_center", "median_share_first"),
             ("median_share_first_over_even_spread", "median_share_first_over_even_spread"),
             ("median_share_last_center", "median_share_last"),
             ("median_lag1", "median_lag1"), ("count_lag1_neg", "count_lag1_neg")]
    out = []
    for a, b in pairs:
        va, vb = weak_stats.get(a), screen.get(b)
        rec = {"statistic_weak": a, "statistic_cd": b, "weak": va, "cd": vb}
        if va is None or vb is None:
            rec.update(ratio=None, factor_ge_3=None)
        elif vb == 0 or va == 0:
            rec.update(ratio=None, factor_ge_3=(va != vb), note="one value is 0")
        elif (va > 0) != (vb > 0):
            rec.update(ratio=va / vb, factor_ge_3=True, note="sign differs")
        else:
            ratio = va / vb
            rec.update(ratio=ratio, factor_ge_3=bool(ratio >= FACTOR or ratio <= 1 / FACTOR))
        out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def main() -> int:
    vm, mm = data_provenance()
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
          flush=True)
    script_sha256 = {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_MODULES}

    models = w.model_records()
    ctrl = te_rows([PC_CONTROL / "target_error.json", PC_CONTROL / "data-bm" / "target_error.json"])
    if len(ctrl) != 111:
        raise SystemExit(f"control rows {len(ctrl)} != 111")

    all_rows, per_config, configs_out, end_w = [], {}, {}, {}
    linear_scale = {}
    for m, n in w.CONFIGS:
        screen = te_rows([w.screen_dir(m) / "target_error.json",
                      w.screen_dir(m) / "data-bm" / "target_error.json"])
        screen_struct, _ = screen_structure(m)
        if len(screen) != 111 or len(screen_struct) != 111:
            raise SystemExit(f"screen m{m} rows {len(screen)} / {len(screen_struct)} != 111")
        samples_meta = {}
        for seed in w.SEEDS:
            for model in models:
                mid = model["model_id"]
                grp = "data-bm" if mid in w.BM_MODEL_IDS else "data"
                meta = json.loads((w.screen_dir(m) / grp / f"s{seed}" / "meta.json").read_text())
                if meta["manifest_hash"] != vm["manifest_hash"] or \
                        meta["models_manifest_hash"] != mm["manifest_hash"]:
                    raise SystemExit(f"m{m} {grp} s{seed}: manifest hash differs")
                mrec = meta["models"][mid]
                samples_meta[f"s{seed}/{mid}"] = {
                    "source_npz": rel(w.sample_path(m, seed, mid)),
                    "source_npz_sha256": sha256_file(w.sample_path(m, seed, mid)),
                    "replicates": f"0:{n} (first {n} of {mrec['replicates']})",
                    "root_seed": seed, "seed": mrec.get("seed"),
                    "draw_stream": mrec.get("draw_stream"),
                    "models_json_index": mrec.get("models_json_index"),
                    "candidates_gate_order_index": mrec.get("candidates_gate_order_index"),
                    "scale": 1.0, "P": w.P, "d": 1,
                    "kept_draw_indices_first_N": mrec["kept_draw_indices"][:n],
                    "draws_source": mrec.get("draws"), "failures_source": mrec.get("failures"),
                    "stop": mrec.get("stop"),
                }
                s = w.load_weak(m, n, seed, mid)
                dt = w.grid_dt(s["t"], m)
                for h in w.H_VALUES:
                    end_w[(m, h, mid)] = w.end_weights(h, dt)
                    if (m, h) not in linear_scale:
                        a, b = w.weights(h, dt)
                        l = np.arange(-h, h + 1)
                        # y of x(t) = t at any center, in units of x' = 1
                        linear_scale[(m, h)] = float(np.sum(b * l * dt))
                    Y = w.weak_target(s["X"], s["t"], m, h)
                    for eq in model["equations"]:
                        r = w.equation_weak_error(model, eq, s["X"], s["t"], s["species"], m, h,
                                                  Y=Y)
                        key = (seed, mid, eq["variable"])
                        if r["rows"] != n * (m - 2 * h):
                            raise SystemExit(f"rows {r['rows']} != N(M - 2H)")
                        c, g, gs = ctrl[key], screen[key], screen_struct[key]
                        r.update({"M": m, "N": n, "H": h, "seed": seed, "group": grp,
                                  "e_control": float(c["e"]),
                                  "ratio_e_w_over_e_control": r["e_w"] / float(c["e"]),
                                  "e_cd": float(g["e"]),
                                  "ratio_e_cd_over_e_control": float(g["e"]) / float(c["e"]),
                                  "cd_lag1": gs.get("residual_lag1_autocorr"),
                                  "cd_share_first": gs.get("residual_ss_share_t0"),
                                  "cd_share_last": gs.get("residual_ss_share_tM")})
                        if abs(float(gs["e"]) - float(g["e"])) > 1e-12 * max(1.0, float(g["e"])):
                            raise SystemExit(f"screen structure e differs at {key}")
                        all_rows.append(r)
                        per_config.setdefault((m, h), []).append(r)
        for h in w.H_VALUES:
            name = w.config_name(m, n, h)
            doc = {"config_id": name, "M": m, "N": n, "H": h,
                   "P": w.P, "d": 1, "scale": 1.0,
                   "sample_storage": ("index reference, no copy: the weak-form sample of (seed, model) "
                                      "is X[0:N] and t of source_npz (srcontrol.perturb_d_weak."
                                      "load_weak); t holds t_1..t_{M-1} (t_0 dropped; weight 0 at "
                                      "c = H, l = -H)"),
                   "centers_per_replicate": m - 2 * h, "rows_per_equation": n * (m - 2 * h),
                   "center_grid_indices": f"{h}..{m - 1 - h}",
                   "weights_rule": ("a_l = phi(l/H)/sum phi(m/H); b_l = -phi'(l/H)/(H dt sum "
                                    "phi(m/H)); phi(s) = (1 - s^2)^4"),
                   "a": w.weights(h, 1.0)[0].tolist(),
                   "b_times_dt": w.weights(h, 1.0)[1].tolist(),
                   "random_seeds": {"root_seeds": list(w.SEEDS),
                          "draw_stream_rule": ("SeedSequence(seed).spawn(20) child i for the i-th "
                                               "data/models.json model; spawn(27) child 20 + i "
                                               "for the i-th model in candidates_gate.json order"),
                          "scale": 1.0, "P": w.P, "pysr_random_state": None},
                   "samples": samples_meta, **provenance_record(vm, mm)}
            write_json(w.WEAK_ROOT / name / "sample.json", doc)
            configs_out[name] = {"M": m, "N": n, "H": h,
                                 "sample_json": rel(w.WEAK_ROOT / name / "sample.json")}
        print(f"m{m}: done", flush=True)

    # summaries, selection, gate
    classes = {"saturating": lambda r: r["kinetic_class"] == "saturating",
               "mass_action": lambda r: r["kinetic_class"] == "mass_action",
               "all": lambda r: True}
    summaries, cd_summaries, comparisons = {}, {}, {}
    for (m, h), rows in per_config.items():
        if len(rows) != 111:
            raise SystemExit(f"m{m} h{h}: {len(rows)} pairs")
        summaries[f"m{m}-h{h}"] = {k: summary([r for r in rows if f(r)], m, h)
                                   for k, f in classes.items()}
        if f"m{m}" not in cd_summaries:
            cd_summaries[f"m{m}"] = {k: cd_summary([r for r in rows if f(r)], m)
                                     for k, f in classes.items()}
        comparisons[f"m{m}-h{h}"] = {k: compare(summaries[f"m{m}-h{h}"][k], cd_summaries[f"m{m}"][k])
                                     for k in classes}
    selection = {}
    carried = []
    for m, n in w.CONFIGS:
        meds = {h: summaries[f"m{m}-h{h}"]["saturating"]["median_e_w_over_e_control"]
                for h in w.H_VALUES}
        chosen = min(w.H_VALUES, key=lambda h: (meds[h], h))
        gate_value = meds[chosen]
        passed = bool(gate_value <= GATE)
        if passed:
            carried.append(m)
        selection[f"m{m}"] = {"M": m, "N": n,
                              "median_e_w_over_e_control_saturating": {str(h): meds[h]
                                                                       for h in w.H_VALUES},
                              "chosen_H": chosen, "gate_value": gate_value, "gate": GATE,
                              "carried": passed,
                              "config_id": w.config_name(m, n, chosen),
                              "cd_reference_median_e_cd_over_e_control_saturating":
                                  summaries[f"m{m}-h{chosen}"]["saturating"]
                                  ["median_e_cd_over_e_control"]}

    ends = {f"m{m}-h{h}": {"max_abs_end_weight_over_models": max(v["max_abs"] for (mm_, hh, _), v
                                                                 in end_w.items()
                                                                 if mm_ == m and hh == h),
                           "all_le_1e-15": all(v["all_le_1e-15"] for (mm_, hh, _), v
                                               in end_w.items() if mm_ == m and hh == h),
                           "models": len([1 for (mm_, hh, _) in end_w if mm_ == m and hh == h])}
            for m, _ in w.CONFIGS for h in w.H_VALUES}

    vm2, mm2 = data_provenance()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("manifest changed during the run")
    sha_check = {f: sha256_file(REPO_ROOT / f) == script_sha256[f] for f in SCRIPT_MODULES}
    if not all(sha_check.values()):
        raise SystemExit(f"script sha256 changed during the run: {sha_check}")

    doc = {
        "command": COMMAND, "written_at_utc": now_utc(),
        **provenance_record(vm, mm), "script_sha256_unchanged_at_end": sha_check,
        "random_seeds": {"root_seeds": list(w.SEEDS),
               "draw_stream_rule": ("SeedSequence(seed).spawn(20) child i for the i-th "
                                    "data/models.json model; spawn(27) child 20 + i for the i-th "
                                    "model in candidates_gate.json order; per-model child in each "
                                    "configuration's sample.json"),
               "scale": 1.0, "P": w.P, "pysr_random_state": None,
               "pysr_random_state_note": "no fit in stage (a)"},
        "definition": {
            "phi": "(1 - s^2)^4 on |s| <= 1", "s": "(t - t_c)/(H dt)", "dt": "stop / (M - 1)",
            "a_l": "phi(l/H) / sum_m phi(m/H)", "b_l": "-phi'(l/H) / (H dt sum_m phi(m/H))",
            "centers": "c = H..M-1-H", "y_c": "sum_l b_l x(t_{c+l})",
            "F_c": "sum_l a_l f(x(t_{c+l}))",
            "e_w": "||y - F(f_dep)|| / ||y|| over all rows of the sample",
            "L_dep": "mean((y - F(f_dep))^2) / var(y), population variance",
            "f_dep": ("srcontrol.estimate.deposited_column (lambdify of deposited_rhs; "
                      "BIOMD0000001047/900 records from candidates_gate.json)"),
            "structure": ("srcontrol.estimate.residual_statistics on (N, M - 2H) arrays: share of "
                          "squared residual at the first and last center over replicates, lag-1 "
                          "autocorrelation over consecutive centers within a replicate"),
            "end_weights": ("a_{+-H} = b_{+-H} = 0.0 exactly; sums run over l = -(H-1)..H-1; "
                            "t_0 (not stored) never enters"),
        },
        "end_weight_check": ends,
        "linear_function_weak_target": {
            f"m{m}-h{h}": v for (m, h), v in linear_scale.items()},
        "linear_function_weak_target_note": ("y_c for x(t) = t (x' = 1) under the stated trapezoid "
                                             "weights, independent of dt and M; F_c(1) = 1. The "
                                             "difference from 1 is the discretization bias of the "
                                             "integration by parts at each H"),
        "configs": configs_out,
        "rows_per_equation": {f"m{m}-h{h}": n * (m - 2 * h) for m, n in w.CONFIGS
                              for h in w.H_VALUES},
        "e_control_source": [rel(PC_CONTROL / "target_error.json"),
                             rel(PC_CONTROL / "data-bm" / "target_error.json")],
        "e_cd_source": {f"m{m}": [rel(w.screen_dir(m) / "target_error.json"),
                                  rel(w.screen_dir(m) / "data-bm" / "target_error.json"),
                                  rel(w.screen_dir(m) / "target_error_structure.json")]
                        for m, _ in w.CONFIGS},
        "e_cd_note": "screen central-difference e over all N = 100 replicates of the screen sample",
        "selection_rule": ("per M the H with the smallest median e_w / e_control over the 42 "
                           "saturating pairs, ties to the smaller H; M carried to stage (b) only "
                           "if that median <= 2"),
        "selection": selection,
        "carried_M": carried,
        "summaries": summaries,
        "cd_summaries": cd_summaries,
        "comparison_weak_vs_cd_factor3": comparisons,
        "pairs": all_rows,
    }
    write_json(PILOT_JSON, doc)
    PILOT_MD.write_text(markdown(doc))
    print(f"wrote {rel(PILOT_JSON)} and {rel(PILOT_MD)}", flush=True)
    for k, v in selection.items():
        print(k, json.dumps(_clean(v)), flush=True)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


def fmt(v, spec=".3g"):
    return "-" if v is None else format(v, spec)


def markdown(doc: dict) -> str:
    L = ["# Weak-form no-fit pilot", "",
         f"Command: `{doc['command']}`. Written {doc['written_at_utc']}.",
         f"data/ manifest_hash {doc['manifest_hash']}; runs/perturb-c/models/ manifest_hash "
         f"{doc['models_manifest_hash']}.", "",
         "Sample: first N replicates of runs/perturb-d/screen/m<M>-n100-d1 (index reference, no "
         "copy). e_control: perturb-c control central-difference e. e_cd: screen central-difference "
         "e at the same M (N = 100).", "",
         "## Gate (median e_w / e_control over 42 saturating pairs; carry if <= 2)", "",
         "| M | N | H=3 | H=5 | H=8 | chosen H | gate value | carried |",
         "|---|---|---|---|---|---|---|---|"]
    for s in doc["selection"].values():
        mv = s["median_e_w_over_e_control_saturating"]
        L.append(f"| {s['M']} | {s['N']} | {fmt(mv['3'])} | {fmt(mv['5'])} | {fmt(mv['8'])} | "
                 f"{s['chosen_H']} | {fmt(s['gate_value'])} | {s['carried']} |")
    L += ["", f"Carried M: {doc['carried_M']}", "",
          "## Medians of e_w / e_control by class", "",
          "| config | saturating (42) | mass_action (69) | all (111) | median e_w all | "
          "median e_cd/e_control sat | count e_w<=0.05 | lag1<0 | share first / even | "
          "share last |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in doc["summaries"].items():
        L.append(f"| {k} | {fmt(s['saturating']['median_e_w_over_e_control'])} | "
                 f"{fmt(s['mass_action']['median_e_w_over_e_control'])} | "
                 f"{fmt(s['all']['median_e_w_over_e_control'])} | {fmt(s['all']['median_e_w'])} | "
                 f"{fmt(s['saturating']['median_e_cd_over_e_control'])} | "
                 f"{s['all']['count_e_w_le_0.05']} | {s['all']['count_lag1_neg']} | "
                 f"{fmt(s['all']['median_share_first_over_even_spread'])} | "
                 f"{fmt(s['all']['median_share_last_center'])} |")
    L += ["", "## Screen central-difference reference (same M, all 111 pairs)", "",
          "| M | median e | count e<=0.05 | lag1<0 | median lag1 | share first / even | "
          "share last |", "|---|---|---|---|---|---|---|"]
    for k, s in doc["cd_summaries"].items():
        a = s["all"]
        L.append(f"| {k} | {fmt(a['median_e'])} | {a['count_e_le_0.05']} | {a['count_lag1_neg']} | "
                 f"{fmt(a['median_lag1'])} | {fmt(a['median_share_first_over_even_spread'])} | "
                 f"{fmt(a['median_share_last'])} |")
    L += ["", "## Statistics differing from the screen reference by a factor >= 3 (all 111 pairs)", ""]
    for k, cmp in doc["comparison_weak_vs_cd_factor3"].items():
        flagged = [c for c in cmp["all"] if c.get("factor_ge_3")]
        L.append(f"- {k}: " + ("; ".join(f"{c['statistic_weak']} {fmt(c['weak'])} vs "
                                         f"{fmt(c['cd'])}" + (f" ({c['note']})" if c.get('note')
                                                              else "")
                                         for c in flagged) if flagged else "none"))
    L += ["", "## End weights and linear-function check", ""]
    for k, v in doc["end_weight_check"].items():
        L.append(f"- {k}: max |end weight| {v['max_abs_end_weight_over_models']:.1e} over "
                 f"{v['models']} models; all <= 1e-15: {v['all_le_1e-15']}")
    for k, v in doc["linear_function_weak_target"].items():
        L.append(f"- {k}: y_c for x = t is {v:.6f} (F_c(1) = 1)")
    L += ["", "Per-pair rows (e_w, L_dep, e_control, ratio, structure) are in pilot.json `pairs`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
