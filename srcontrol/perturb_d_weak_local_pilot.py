"""perturb-d weak-form local fit pilot: scoring and summary of the local weak-form saturating fits.

    .venv/bin/python -m srcontrol.perturb_d_weak_local_pilot score
    .venv/bin/python -m srcontrol.perturb_d_weak_local_pilot summarize

score: for each carried configuration (runs/perturb-d/weak/pilot-r1.json carried_M, chosen H) two
invocations of srcontrol.perturb_d_weak_score score --mode weak, each with one single-run pool per
sample s80007, s80008, s80009 (random_state j, r = 0), selection rule relative k = 1, thresholds
from the configuration's own weak target-error files (runs/perturb-d/weak/<config>/
target_error.json and data-bm/target_error.json):
  --models BIOMD0000000275 BIOMD0000000891 BIOMD0000000897 BIOMD0000001023   (fits/)
  --models BIOMD0000001047 BIOMD0000000900                                   (fits-bm/)
The scorer checks its script sha256 values before scoring. The local runs hold hof files for the 14
saturating equations only; the mass_action equations of the scored data models count as not
recovered (no hall-of-fame file) and only saturating counts are read.

summarize: reads the score.json files, the runs' run_meta.json, the driver logs (per-equation
'Full dataset evaluations per second' as printed by SymbolicRegression.jl's progress bar, last
value before the equation's result line) and runs/perturb-d/early/local-pilot.json; writes
runs/perturb-d/weak/local-pilot.json and local-pilot.md with per-sample saturating counts with and
without the output step, recovered equations, the early-window reference counts, wall times, throughput,
and the carry rule (carry at a sum over 3 samples with output step >= 18, at most 2).

This module imports neither pysr nor roadrunner.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from srcontrol.perturb_c_models_pin import verify as verify_models_manifest

ROOT = Path(__file__).resolve().parents[1]
PY = ".venv/bin/python"
WEAK = "runs/perturb-d/weak"
LOCAL = f"{WEAK}/local"
EARLY_LOCAL = "runs/perturb-d/early/local-pilot.json"
SEEDS = [80007, 80008, 80009]
DATA_MODELS = ["BIOMD0000000275", "BIOMD0000000891", "BIOMD0000000897", "BIOMD0000001023"]
BM_MODELS = ["BIOMD0000001047", "BIOMD0000000900"]
SAT14 = ["BIOMD0000000275:F", "BIOMD0000000275:M_C", "BIOMD0000001023:Immune_cells",
         "BIOMD0000000891:u", "BIOMD0000000891:v", "BIOMD0000000891:w", "BIOMD0000000897:E",
         "BIOMD0000001047:delta1", "BIOMD0000001047:delta2", "BIOMD0000001047:notch1",
         "BIOMD0000001047:notch2", "BIOMD0000000900:C", "BIOMD0000000900:B",
         "BIOMD0000000900:T"]
THRESHOLD_C = 18
MAX_CARRIED = 2
TRACKED = ["BIOMD0000001047:delta1", "BIOMD0000001047:delta2", "BIOMD0000000891:w"]


def sha(path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def carried() -> list[dict]:
    pilot = json.loads((ROOT / WEAK / "pilot-r1.json").read_text())
    out = []
    for m in pilot["carried_M"]:
        s = pilot["selection"][f"m{m}"]
        out.append({"config": s["config_id"], "M": m, "N": s["N"], "H": s["chosen_H"],
                    "gate_value": s["gate_value"]})
    return out


def invocations(c: dict) -> list[dict]:
    cfg = c["config"]
    out = []
    for sub, ssub, models, tfile in (("fits", "score", DATA_MODELS, "target_error.json"),
                                     ("fits-bm", "score-bm", BM_MODELS,
                                      "data-bm/target_error.json")):
        argv = ["score", "--mode", "weak"]
        for s in SEEDS:
            argv += ["--pool", f"{LOCAL}/{cfg}/{sub}/c13w-rs{s - 80000}-s{s}"]
        argv += ["--out", f"{LOCAL}/{cfg}/{ssub}/rule-relative-k1",
                 "--thresholds", f"{WEAK}/{cfg}/{tfile}", "--selection-rule", "relative",
                 "--k", "1.0", "--models", *models]
        out.append({"argv": argv, "out": f"{LOCAL}/{cfg}/{ssub}/rule-relative-k1",
                    "command": " ".join([PY, "-m", "srcontrol.perturb_d_weak_score", *argv])})
    return out


def score() -> int:
    for c in carried():
        for inv in invocations(c):
            print(inv["command"], flush=True)
            proc = subprocess.run([PY, "-m", "srcontrol.perturb_d_weak_score", *inv["argv"]],
                                  cwd=ROOT, capture_output=True, text=True)
            print(proc.stdout + proc.stderr, flush=True)
            if proc.returncode != 0:
                print(f"exit {proc.returncode}; stop", file=sys.stderr)
                return 1
    return 0


RATE = re.compile(r"Full dataset evaluations per second: ([0-9.eE+-]+)")
RESULT = re.compile(r"^\[(\d+)/(\d+)\] (\S+) (\S+): ([0-9.]+) s")
START = re.compile(r"^driver: \S+ start (\S+) s(\d+) (\S+):")


def parse_log(path: Path) -> dict:
    """{(seed, model:variable): last printed rate before the equation's result line}."""
    out, seed, last = {}, None, None
    for raw in path.read_bytes().decode("utf-8", "replace").replace("\r", "\n").split("\n"):
        line = raw.strip()
        m = START.match(line)
        if m:
            seed, last = int(m.group(2)), None
            continue
        m = RATE.search(line)
        if m:
            try:
                last = float(m.group(1).rstrip("."))
            except ValueError:
                pass
            continue
        m = RESULT.match(line)
        if m and seed is not None:
            out[(seed, f"{m.group(3)}:{m.group(4)}")] = last
            last = None
    return out


def summarize() -> int:
    from srcontrol.pooled_score import verify_manifest

    vm = verify_manifest()
    mh = verify_models_manifest()
    early_local = json.loads((ROOT / EARLY_LOCAL).read_text())
    early_local_counts = {k: {s: {"with": v["per_sample"][s]["with_output_step"],
                          "without": v["per_sample"][s]["without_output_step"],
                          "recovered_with": v["per_sample"][s]["recovered_with"]}
                      for s in v["per_sample"]} | {"sum_with": v["sum_with"],
                                                   "sum_without": v["sum_without"]}
                  for k, v in early_local["sets"].items()}
    configs = {}
    for c in carried():
        cfg = c["config"]
        rates = parse_log(ROOT / LOCAL / f"driver-{cfg}.log")
        invs = invocations(c)
        docs = [json.loads((ROOT / i["out"] / "score.json").read_text()) for i in invs]
        per_sample = {}
        for s in SEEDS:
            pools = [next(p for p in d["pools"] if p["sample_seed"] == s) for d in docs]
            eqs = {f"{e['model_id']}:{e['variable']}": e for p in pools for e in p["equations"]
                   if e["kinetic_class"] == "saturating"}
            if sorted(eqs) != sorted(SAT14):
                raise SystemExit(f"{cfg} s{s}: saturating equations {sorted(eqs)} != SAT14")
            runs = {}
            walls, eq_rates = {}, {}
            for sub, grp in (("fits", "data"), ("fits-bm", "data-bm")):
                run = f"{LOCAL}/{cfg}/{sub}/c13w-rs{s - 80000}-s{s}"
                meta = json.loads((ROOT / run / "run_meta.json").read_text())
                for e in meta["equations"]:
                    key = f"{e['model_id']}:{e['variable']}"
                    walls[key] = e["wall_time_s"]
                    eq_rates[key] = rates.get((s, key))
                runs[grp] = {"run": run, "status": meta["status"],
                             "random_state": meta["random_state"],
                             "sample": meta["sample"]["path"], "sample_N": meta["sample"]["N"],
                             "julia_nthreads": meta["threads"].get("julia_nthreads"),
                             "PYTHON_JULIACALL_THREADS": meta["threads"]["PYTHON_JULIACALL_THREADS"],
                             "threads_source": meta["threads"]["source"],
                             "timing": meta["timing"], "errors": meta["errors"],
                             "objective": meta["objective"]["name"],
                             "objective_sha256": meta["objective"]["sha256"],
                             "config_sha256_file": meta["config"]["sha256_file"],
                             "manifest_hash": meta["manifest_hash"],
                             "models_manifest_hash": meta["models_manifest_hash"],
                             "command": meta["command"]}
            rw = [k for k in SAT14 if eqs[k]["with"]["verdict"]]
            rwo = [k for k in SAT14 if eqs[k]["without"]["verdict"]]
            ctrl = early_local_counts["control"][f"s{s}"]["recovered_with"]
            per_sample[f"s{s}"] = {
                "with_output_step": len(rw), "without_output_step": len(rwo), "of": 14,
                "recovered_with": rw, "recovered_without": rwo,
                "not_recovered_with": [k for k in SAT14 if k not in rw],
                "saturating_without_hof": [k for k in SAT14 if not eqs[k]["member_front_sizes"]],
                "false_positive_flagged": [k for k in SAT14 if eqs[k]["false_positive_check"]
                                           and eqs[k]["false_positive_check"]["above_tau"]
                                           is not False],
                "vs_early_local_control": {"control_only": [k for k in ctrl if k not in rw],
                                         "config_only": [k for k in rw if k not in ctrl]},
                "tracked": {k: {"weak": k in rw, "early_local_control": k in ctrl,
                                "selected": eqs[k]["selected"]["equation_named"]
                                if eqs[k]["selected"] else None,
                                "selected_L": eqs[k]["selected"]["L"]
                                if eqs[k]["selected"] else None,
                                "L_dep": eqs[k]["thresholds_applied"]["L_dep"],
                                "output_skeleton": eqs[k]["with"].get("output_skeleton"),
                                "deposited_skeleton": eqs[k]["with"].get("deposited_skeleton")}
                            for k in TRACKED},
                "equation_wall_s": walls,
                "equation_full_dataset_evals_per_s": eq_rates,
                "root_seed": s, "random_state": s - 80000, "runs": runs,
            }
        sum_with = sum(v["with_output_step"] for v in per_sample.values())
        sum_without = sum(v["without_output_step"] for v in per_sample.values())
        all_walls = [w for v in per_sample.values() for w in v["equation_wall_s"].values()
                     if w is not None]
        all_rates = [r for v in per_sample.values()
                     for r in v["equation_full_dataset_evals_per_s"].values() if r is not None]
        configs[cfg] = {
            **c, "score_commands": [i["command"] for i in invs],
            "score_outputs": [i["out"] for i in invs],
            "thresholds": [f"{WEAK}/{cfg}/target_error.json",
                           f"{WEAK}/{cfg}/data-bm/target_error.json"],
            "fit_commands": [r["command"] for v in per_sample.values() for r in v["runs"].values()],
            "per_sample": per_sample, "sum_with": sum_with, "sum_without": sum_without, "of": 42,
            "equation_wall_s_median": statistics.median(all_walls),
            "equation_wall_s_min": min(all_walls), "equation_wall_s_max": max(all_walls),
            "equation_full_dataset_evals_per_s_median": (statistics.median(all_rates)
                                                         if all_rates else None),
            "n_equation_rates": len(all_rates),
            "carried_to_c": sum_with >= THRESHOLD_C,
        }
    eligible = sorted([k for k, v in configs.items() if v["carried_to_c"]],
                      key=lambda k: -configs[k]["sum_with"])
    carried_c = eligible[:MAX_CARRIED]
    early_local_walls = [w for v in early_local["sets"]["control"]["per_sample"].values()
                 for r in v["runs"].values() for w in r["equation_wall_s"].values()]
    pilot_r1 = json.loads((ROOT / WEAK / "pilot-r1.json").read_text())
    completeness = {
        "pilot_r1_pairs": len(pilot_r1["pairs"]),
        "pilot_r1_expected": 2 * 3 * 111,
        "pilot_r1_chosen_H_and_gate": {k: {"chosen_H": v["chosen_H"],
                                           "gate_value": v["gate_value"]}
                                       for k, v in pilot_r1["selection"].items()},
        "pilot_r1_fields_present": all(all(f in p for f in ("e_w", "e_control", "share_first_center",
                                                             "share_last_center", "lag1"))
                                       for p in pilot_r1["pairs"]),
        "local_pilot_configs": sorted(configs),
        "local_pilot_per_sample_counts_complete": all(
            len(v["per_sample"]) == 3 and all(ps["of"] == 14 for ps in v["per_sample"].values())
            for v in configs.values()),
        "fit_and_score_commands_present": all(v["fit_commands"] and v["score_commands"]
                                              for v in configs.values()),
    }
    completeness["value"] = (completeness["pilot_r1_pairs"] == completeness["pilot_r1_expected"]
                    and completeness["pilot_r1_fields_present"]
                    and sorted(configs) == sorted(c["config"] for c in carried())
                    and completeness["local_pilot_per_sample_counts_complete"]
                    and completeness["fit_and_score_commands_present"])
    doc = {
        "written_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commands": {
            "pointwise_check": "srcontrol.perturb_d_weak_score score --mode pointwise (see "
                               "pointwise_check)",
            "target_error": [f".venv/bin/python -m srcontrol.perturb_d_weak_score target-error "
                             f"--m {c['M']} --n {c['N']} --h {c['H']}" for c in carried()],
            "loss_check": ".venv/bin/python -m srcontrol.perturb_d_weak_fit check-loss --out "
                          "runs/perturb-d/weak/local/loss-check.json",
            "fits": [f"JULIA_NUM_GC_THREADS=1 .venv/bin/python -u runs/perturb-d/weak/local/"
                     f"driver.py fit {c['config']}" for c in carried()],
            "score": ".venv/bin/python -m srcontrol.perturb_d_weak_local_pilot score",
            "summarize": ".venv/bin/python -m srcontrol.perturb_d_weak_local_pilot summarize"},
        "data_provenance": {"verify_manifest_exit_code": vm["exit_code"], "manifest_hash": vm["manifest_hash"],
               "models_manifest_exit_code": mh["exit_code"],
               "models_manifest_hash": mh["manifest_hash"]},
        "random_seeds": {"root_seed": "8000j, j in {7, 8, 9}", "P": 25.0, "scale": 1.0,
               "draw_stream_child": ("per model in each run_meta.json random_seeds.per_model "
                                     "(sample.json)"),
               "pysr_random_state": "j (r = 0) for every run"},
        "script_sha256": {"srcontrol/perturb_d_weak_local_pilot.py":
                          sha("srcontrol/perturb_d_weak_local_pilot.py")},
        "equations": SAT14,
        "objective": "revised-norm weak-form full objective (PySR loss_function), c13 otherwise",
        "loss_check": "runs/perturb-d/weak/local/loss-check.json",
        "pointwise_check": {
            "outputs": ["runs/perturb-d/weak/local/pointwise-check/score/score.json",
                        "runs/perturb-d/weak/local/pointwise-check/score-bm/score.json"],
            "per_sample_with": _pointwise_counts("with"),
            "per_sample_without": _pointwise_counts("without"),
            "early_local_per_sample_with": {s: early_local_counts["control"][s]["with"] for s in
                                    ("s80007", "s80008", "s80009")},
            "early_local_per_sample_without": {s: early_local_counts["control"][s]["without"] for s in
                                       ("s80007", "s80008", "s80009")}},
        "configs": configs,
        "early_local_reference": {k: {"per_sample_with": {s: early_local_counts[k][s]["with"]
                                                  for s in ("s80007", "s80008", "s80009")},
                              "per_sample_without": {s: early_local_counts[k][s]["without"]
                                                     for s in ("s80007", "s80008", "s80009")},
                              "sum_with": early_local_counts[k]["sum_with"],
                              "sum_without": early_local_counts[k]["sum_without"]}
                          for k in ("control", "m51-n80", "m101-n40")},
        "early_local_reference_note": ("early-window local c13 fits (pointwise central-difference target, "
                               "elementwise loss), 10 Julia threads, scored against each "
                               "configuration's own central-difference target error; "
                               "m51-n80 / m101-n40 are the early-window configurations"),
        "throughput": {
            "weak_equation_wall_s_median": {k: v["equation_wall_s_median"]
                                            for k, v in configs.items()},
            "weak_full_dataset_evals_per_s_median": {
                k: v["equation_full_dataset_evals_per_s_median"] for k, v in configs.items()},
            "early_local_control_equation_wall_s_median": statistics.median(early_local_walls),
            "rate_definition": ("SymbolicRegression.jl 2.4.1 progress-bar value 'Full dataset "
                                "evaluations per second' (20 s running mean of num_evals, where "
                                "each candidate evaluation adds the batch fraction batch_size / n "
                                "= 128 / 4000 under c13's batching 'auto'); the weak objective "
                                "evaluates all 4000 rows on every call, so the printed value is "
                                "0.032 x the number of objective calls per second; the last value "
                                "printed before the equation's result line"),
            "iterations": "not exposed: the progress bar prints a percentage of 1e8 iterations "
                          "(0%) and no count",
        },
        "rule_b_to_c": {"rule": "carry if sum over 3 samples of saturating recovered with output "
                                "step >= 18; at most 2",
                        "threshold": THRESHOLD_C, "max": MAX_CARRIED,
                        "counts": {k: v["sum_with"] for k, v in configs.items()},
                        "carried": carried_c},
        "completeness_check": completeness,
        "local_counts_use": "local counts rank configurations only; they do not decide the "
                            "control criteria",
    }
    out = ROOT / WEAK / "local-pilot.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    (ROOT / WEAK / "local-pilot.md").write_text(markdown(doc))
    print(json.dumps({"counts": doc["rule_b_to_c"]["counts"],
                      "carried": carried_c, "completeness_check": completeness["value"],
                      "throughput": doc["throughput"]}, indent=1))
    return 0


def _pointwise_counts(side: str) -> dict:
    out = {}
    for sub in ("score", "score-bm"):
        d = json.loads((ROOT / LOCAL / "pointwise-check" / sub / "score.json").read_text())
        for p in d["pools"]:
            out[p["pool"]] = out.get(p["pool"], 0) + p[f"counts_{side}"]["saturating"]
    return out


def markdown(doc: dict) -> str:
    L = ["# Weak-form local fits", "",
         f"Written {doc['written_at_utc']}. data/ manifest {doc['data_provenance']['manifest_hash']}; "
         f"runs/perturb-c/models/ manifest {doc['data_provenance']['models_manifest_hash']}.", "",
         "Saturating equations recovered (of 14 per sample, 42 in total), single run per sample "
         "(random_state j), with / without output step.", "",
         "| set | s80007 | s80008 | s80009 | sum with | sum without |",
         "|---|---|---|---|---|---|"]
    for k, v in doc["configs"].items():
        ps = v["per_sample"]
        L.append(f"| weak {k} | " + " | ".join(
            f"{ps[s]['with_output_step']} / {ps[s]['without_output_step']}"
            for s in ("s80007", "s80008", "s80009")) + f" | {v['sum_with']} | {v['sum_without']} |")
    for k, v in doc["early_local_reference"].items():
        L.append(f"| early-window local {k} | " + " | ".join(
            f"{v['per_sample_with'][s]} / {v['per_sample_without'][s]}"
            for s in ("s80007", "s80008", "s80009")) + f" | {v['sum_with']} | {v['sum_without']} |")
    pc = doc["pointwise_check"]
    L += ["", f"Pointwise-mode check (early-window local control fits, control target error): "
              f"with {pc['per_sample_with']}, early-window local "
              f"{pc['early_local_per_sample_with']}; without {pc['per_sample_without']}, "
              f"early-window local {pc['early_local_per_sample_without']}.", ""]
    L += ["Recovered equations (with output step):", ""]
    for k, v in doc["configs"].items():
        for s, p in v["per_sample"].items():
            L.append(f"- {k} {s}: {', '.join(p['recovered_with']) or 'none'}; vs early-window "
                     f"local control: control only {p['vs_early_local_control']['control_only']}, "
                     f"weak only {p['vs_early_local_control']['config_only']}")
    t = doc["throughput"]
    L += ["", f"Throughput: median per-equation wall {t['weak_equation_wall_s_median']} s "
              f"(early-window local control {t['early_local_control_equation_wall_s_median']:.1f} s); median printed "
              f"full-dataset evaluations per second {t['weak_full_dataset_evals_per_s_median']} "
              f"(early-window local: not recorded). {t['rate_definition']}.", "",
          f"Rule (b) -> (c): {doc['rule_b_to_c']['rule']}. Counts {doc['rule_b_to_c']['counts']}; "
          f"carried {doc['rule_b_to_c']['carried']}.", "",
          f"Completeness check: {doc['completeness_check']['value']}.", "",
          doc["local_counts_use"] + ".", ""]
    return "\n".join(L)


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "score":
        return score()
    if len(sys.argv) == 2 and sys.argv[1] == "summarize":
        return summarize()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
