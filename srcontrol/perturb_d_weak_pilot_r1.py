"""perturb-d weak-form no-fit pilot, recomputed with the revised weak-form normalization.

    .venv/bin/python -m srcontrol.perturb_d_weak_pilot_r1
        # data-provenance checks; then
        # runs/perturb-d/weak/pilot-r1.json and pilot-r1.md (pilot.json is not touched)

Same computation as srcontrol.perturb_d_weak_pilot on the same samples (the first N
replicates of runs/perturb-d/screen/m<M>-n100-d1, index reference, no regeneration; the
sample.json files of that module are referenced, not rewritten), with the weak-form target formed
under the revised normalization (srcontrol.perturb_d_weak, norm="revised"):
b_l = -phi'(l/H) / (dt sum_m (-m phi'(m/H))); a_l, the centers and F_c unchanged.

Before any pair is computed, for every (M, H, model grid dt) the identities sum_l a_l = 1 and
sum_l b_l (l dt) = 1 are checked to 1e-14 and recorded.

Selection and gate unchanged: per M the H with the smallest median e_w / e_control over
the 42 saturating pairs (ties to the smaller H); M is carried to fitting only if that median <= 2.
The margin is 2 minus the gate value.

Imports neither pysr nor roadrunner. Reads deposited_rhs only for e_w, L_dep and the structure
statistics. Helper functions are imported
unchanged from srcontrol.perturb_d_weak_pilot.
"""

from __future__ import annotations

import json
import sys

import numpy as np

import srcontrol.perturb_d_weak as w
from srcontrol.perturb_d_weak_pilot import (GATE, PC_CONTROL, PILOT_JSON, compare, fmt,
                                            screen_structure, cd_summary, now_utc, data_provenance, provenance_record,
                                            rel, sha256_file, summary, te_rows, write_json)
from srcontrol.recovery import REPO_ROOT
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

NORM = w.NORM_REVISED
IDENTITY_TOL = 1e-14
PILOT_R1_JSON = w.WEAK_ROOT / "pilot-r1.json"
PILOT_R1_MD = w.WEAK_ROOT / "pilot-r1.md"
COMMAND = ".venv/bin/python -m srcontrol.perturb_d_weak_pilot_r1"

SCRIPT_MODULES = {
    "srcontrol/perturb_d_weak.py": ("weak-form module (weights with the initial and revised "
                                    "norm, target, filter, e_w, objective)"),
    "srcontrol/perturb_d_weak_pilot_r1.py": "this pilot script",
    "srcontrol/perturb_d_weak_pilot.py": ("initial-norm pilot script; helper functions imported unchanged "
                                          "(te_rows, screen_structure, summary, cd_summary, compare, "
                                          "r1, provenance_record)"),
    "srcontrol/estimate.py": ("target-error helpers deposited_column (f_dep evaluation) and "
                              "residual_statistics (residual structure), imported unchanged"),
    "srcontrol/perturb_c_target_error.py": ("perturb-c target-error module; its outputs are read "
                                            "for e_control; not imported"),
    "srcontrol/perturb_target_error.py": ("equation_error, the f_dep evaluation that "
                                          "deposited_column reproduces; not imported"),
    "srcontrol/perturb_c_bm_score.py": "candidate_models (BIOMD0000001047/900 records), unchanged",
    "srcontrol/recovery.py": "parse, symbol_table, MODELS_PATH, REPO_ROOT, unchanged",
    "srcontrol/gap_report.py": "verify_manifest, unchanged",
    "srcontrol/perturb_c_models_pin.py": "runs/perturb-c/models/ manifest verify, unchanged",
    "srcontrol/score.py": "_clean, unchanged",
}


def main() -> int:
    vm, mm = data_provenance()
    print(f"manifest_hash {vm['manifest_hash']} models_manifest_hash {mm['manifest_hash']}",
          flush=True)
    script_sha256 = {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_MODULES}

    initial_pilot = json.loads(PILOT_JSON.read_text())
    models = w.model_records()
    ctrl = te_rows([PC_CONTROL / "target_error.json", PC_CONTROL / "data-bm" / "target_error.json"])
    if len(ctrl) != 111:
        raise SystemExit(f"control rows {len(ctrl)} != 111")

    # identities: sum a = 1, sum b (l dt) = 1 to 1e-14 for every (M, H, model dt)
    identities = []
    for m, n in w.CONFIGS:
        for model in models:
            s = w.load_weak(m, n, w.SEEDS[0], model["model_id"])
            dt = w.grid_dt(s["t"], m)
            for h in w.H_VALUES:
                idn = w.weight_identities(h, dt, NORM)
                idn.update({"M": m, "model_id": model["model_id"],
                            "pass": bool(idn["abs_sum_a_minus_1"] <= IDENTITY_TOL
                                         and idn["abs_sum_b_l_dt_minus_1"] <= IDENTITY_TOL)})
                identities.append(idn)
    if not all(r["pass"] for r in identities):
        raise SystemExit(f"weight identities fail: {[r for r in identities if not r['pass']]}")
    identity_summary = {
        f"H{h}": {"kappa_H": w.kappa(h),
                  "max_abs_sum_a_minus_1": max(r["abs_sum_a_minus_1"] for r in identities
                                               if r["H"] == h),
                  "max_abs_sum_b_l_dt_minus_1": max(r["abs_sum_b_l_dt_minus_1"]
                                                    for r in identities if r["H"] == h),
                  "n_grids": sum(1 for r in identities if r["H"] == h),
                  "all_le_1e-14": all(r["pass"] for r in identities if r["H"] == h)}
        for h in w.H_VALUES}
    print(json.dumps(_clean(identity_summary)), flush=True)

    all_rows, per_config, end_w = [], {}, {}
    for m, n in w.CONFIGS:
        screen = te_rows([w.screen_dir(m) / "target_error.json",
                      w.screen_dir(m) / "data-bm" / "target_error.json"])
        screen_struct, _ = screen_structure(m)
        if len(screen) != 111 or len(screen_struct) != 111:
            raise SystemExit(f"screen m{m} rows {len(screen)} / {len(screen_struct)} != 111")
        for seed in w.SEEDS:
            for model in models:
                mid = model["model_id"]
                grp = "data-bm" if mid in w.BM_MODEL_IDS else "data"
                meta = json.loads((w.screen_dir(m) / grp / f"s{seed}" / "meta.json").read_text())
                if meta["manifest_hash"] != vm["manifest_hash"] or \
                        meta["models_manifest_hash"] != mm["manifest_hash"]:
                    raise SystemExit(f"m{m} {grp} s{seed}: manifest hash differs")
                s = w.load_weak(m, n, seed, mid)
                dt = w.grid_dt(s["t"], m)
                for h in w.H_VALUES:
                    end_w[(m, h, mid)] = w.end_weights(h, dt, NORM)
                    Y = w.weak_target(s["X"], s["t"], m, h, NORM)
                    for eq in model["equations"]:
                        r = w.equation_weak_error(model, eq, s["X"], s["t"], s["species"], m, h,
                                                  Y=Y, norm=NORM)
                        key = (seed, mid, eq["variable"])
                        if r["rows"] != n * (m - 2 * h):
                            raise SystemExit(f"rows {r['rows']} != N(M - 2H)")
                        c, g, gs = ctrl[key], screen[key], screen_struct[key]
                        r.update({"M": m, "N": n, "H": h, "seed": seed, "group": grp,
                                  "norm": NORM,
                                  "source_npz": rel(w.sample_path(m, seed, mid)),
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
        print(f"m{m}: done", flush=True)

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
        comparisons[f"m{m}-h{h}"] = {k: compare(summaries[f"m{m}-h{h}"][k],
                                                cd_summaries[f"m{m}"][k]) for k in classes}
    class_counts = {k: sum(1 for r in per_config[(51, 3)] if f(r)) for k, f in classes.items()}
    if class_counts != {"saturating": 42, "mass_action": 69, "all": 111}:
        raise SystemExit(f"class counts {class_counts}")

    selection, carried = {}, []
    for m, n in w.CONFIGS:
        meds = {h: summaries[f"m{m}-h{h}"]["saturating"]["median_e_w_over_e_control"]
                for h in w.H_VALUES}
        chosen = min(w.H_VALUES, key=lambda h: (meds[h], h))
        gate_value = meds[chosen]
        passed = bool(gate_value <= GATE)
        if passed:
            carried.append(m)
        initial_sel = initial_pilot["selection"][f"m{m}"]
        selection[f"m{m}"] = {
            "M": m, "N": n,
            "median_e_w_over_e_control_saturating": {str(h): meds[h] for h in w.H_VALUES},
            "median_e_w_over_e_control_mass_action": {
                str(h): summaries[f"m{m}-h{h}"]["mass_action"]["median_e_w_over_e_control"]
                for h in w.H_VALUES},
            "median_e_w_over_e_control_all": {
                str(h): summaries[f"m{m}-h{h}"]["all"]["median_e_w_over_e_control"]
                for h in w.H_VALUES},
            "chosen_H": chosen, "gate_value": gate_value, "gate": GATE,
            "margin_2_minus_gate_value": GATE - gate_value, "carried": passed,
            "config_id": w.config_name(m, n, chosen),
            "sample_json": rel(w.WEAK_ROOT / w.config_name(m, n, chosen) / "sample.json"),
            "cd_reference_median_e_cd_over_e_control_saturating":
                summaries[f"m{m}-h{chosen}"]["saturating"]["median_e_cd_over_e_control"],
            "initial_norm_pilot_json": {"median_e_w_over_e_control_saturating":
                                 initial_sel["median_e_w_over_e_control_saturating"],
                                 "chosen_H": initial_sel["chosen_H"],
                                 "gate_value": initial_sel["gate_value"],
                                 "carried": initial_sel["carried"]}}

    ends = {f"m{m}-h{h}": {"max_abs_end_weight_over_models": max(
                               v["max_abs"] for (mm_, hh, _), v in end_w.items()
                               if mm_ == m and hh == h),
                           "all_le_1e-15": all(v["all_le_1e-15"] for (mm_, hh, _), v
                                               in end_w.items() if mm_ == m and hh == h)}
            for m, _ in w.CONFIGS for h in w.H_VALUES}

    vm2, mm2 = data_provenance()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("manifest changed during the run")
    sha_check = {f: sha256_file(REPO_ROOT / f) == script_sha256[f] for f in SCRIPT_MODULES}
    if not all(sha_check.values()):
        raise SystemExit(f"script sha256 changed during the run: {sha_check}")

    configs_out = {w.config_name(m, n, h): {
        "M": m, "N": n, "H": h, "norm": NORM,
        "sample_json": rel(w.WEAK_ROOT / w.config_name(m, n, h) / "sample.json"),
        "sample_json_note": ("initial-norm index-reference record (samples unchanged; its "
                             "weights_rule field states the initial-norm b; the revised b is under "
                             "weights here)"),
        "centers_per_replicate": m - 2 * h, "rows_per_equation": n * (m - 2 * h)}
        for m, n in w.CONFIGS for h in w.H_VALUES}

    doc = {
        "command": COMMAND, "written_at_utc": now_utc(),
        "norm": "revised: b normalized by dt sum_m (-m phi'(m/H))",
        **provenance_record(vm, mm), "script_sha256_unchanged_at_end": sha_check,
        "random_seeds": {"root_seeds": list(w.SEEDS),
               "draw_stream_rule": ("SeedSequence(seed).spawn(20) child i for the i-th "
                                    "data/models.json model; spawn(27) child 20 + i for the i-th "
                                    "model in candidates_gate.json order; per-model child, kept "
                                    "draw indices, draws and failures in each configuration's "
                                    "sample.json"),
               "scale": 1.0, "P": w.P, "pysr_random_state": None,
               "pysr_random_state_note": "no fit in stage (a)"},
        "definition": {
            "phi": "(1 - s^2)^4 on |s| <= 1", "s": "(t - t_c)/(H dt)", "dt": "stop / (M - 1)",
            "a_l": "phi(l/H) / sum_m phi(m/H)",
            "b_l": "-phi'(l/H) / (dt sum_m (-m phi'(m/H)))  (revised norm)",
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
        "weights": {f"H{h}": {"a": w.weights(h, 1.0, NORM)[0].tolist(),
                              "b_times_dt": w.weights(h, 1.0, NORM)[1].tolist(),
                              "kappa_H": w.kappa(h)} for h in w.H_VALUES},
        "weight_identities": {"tolerance": IDENTITY_TOL, "summary": identity_summary,
                              "per_grid": identities},
        "end_weight_check": ends,
        "configs": configs_out,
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
        "initial_norm_record": rel(PILOT_JSON),
        "summaries": summaries,
        "cd_summaries": cd_summaries,
        "comparison_weak_vs_cd_factor3": comparisons,
        "pairs": all_rows,
    }
    write_json(PILOT_R1_JSON, doc)
    PILOT_R1_MD.write_text(markdown(doc))
    print(f"wrote {rel(PILOT_R1_JSON)} and {rel(PILOT_R1_MD)}", flush=True)
    for k, v in selection.items():
        print(k, json.dumps(_clean({kk: vv for kk, vv in v.items()
                                    if kk != "initial_norm_pilot_json"})), flush=True)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


def markdown(doc: dict) -> str:
    L = ["# Weak-form no-fit pilot, revised normalization", "",
         f"Command: `{doc['command']}`. Written {doc['written_at_utc']}.",
         f"data/ manifest_hash {doc['manifest_hash']}; runs/perturb-c/models/ manifest_hash "
         f"{doc['models_manifest_hash']}.", "",
         "b_l = -phi'(l/H) / (dt sum_m (-m phi'(m/H))); a_l unchanged. Samples: first N replicates "
         "of runs/perturb-d/screen/m<M>-n100-d1 (unchanged from the initial-norm pilot). e_control: "
         "perturb-c control central-difference e. The initial-norm record is pilot.json.", "",
         "## Weight identities (tolerance 1e-14, every (M, H, model dt))", "",
         "| H | kappa_H | max abs(sum a - 1) | max abs(sum b l dt - 1) | grids | pass |",
         "|---|---|---|---|---|---|"]
    for k, v in doc["weight_identities"]["summary"].items():
        L.append(f"| {k[1:]} | {v['kappa_H']:.6f} | {v['max_abs_sum_a_minus_1']:.1e} | "
                 f"{v['max_abs_sum_b_l_dt_minus_1']:.1e} | {v['n_grids']} | "
                 f"{v['all_le_1e-14']} |")
    L += ["", "## Gate (median e_w / e_control over 42 saturating pairs; carry if <= 2)", "",
          "| M | N | H=3 | H=5 | H=8 | chosen H | gate value | margin (2 - gate) | carried | "
          "initial-norm gate value |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in doc["selection"].values():
        mv = s["median_e_w_over_e_control_saturating"]
        L.append(f"| {s['M']} | {s['N']} | {fmt(mv['3'], '.4g')} | {fmt(mv['5'], '.4g')} | "
                 f"{fmt(mv['8'], '.4g')} | {s['chosen_H']} | {fmt(s['gate_value'], '.4g')} | "
                 f"{fmt(s['margin_2_minus_gate_value'], '.4g')} | {s['carried']} | "
                 f"{fmt(s['initial_norm_pilot_json']['gate_value'], '.4g')} |")
    L += ["", f"Carried M: {doc['carried_M']}", "",
          "## Medians of e_w / e_control by class and structure", "",
          "| config | saturating (42) | mass_action (69) | all (111) | median e_w all | "
          "count e_w<=0.05 | lag1<0 | median lag1 | share first / even | share last |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in doc["summaries"].items():
        a = s["all"]
        L.append(f"| {k} | {fmt(s['saturating']['median_e_w_over_e_control'], '.4g')} | "
                 f"{fmt(s['mass_action']['median_e_w_over_e_control'], '.4g')} | "
                 f"{fmt(a['median_e_w_over_e_control'], '.4g')} | {fmt(a['median_e_w'])} | "
                 f"{a['count_e_w_le_0.05']} | {a['count_lag1_neg']} | {fmt(a['median_lag1'])} | "
                 f"{fmt(a['median_share_first_over_even_spread'])} | "
                 f"{fmt(a['median_share_last_center'])} |")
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
    L += ["", "Per-pair rows (e_w, L_dep, e_control, ratio, structure) are in pilot-r1.json "
          "`pairs`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
