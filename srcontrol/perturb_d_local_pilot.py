"""perturb-d early-window local fit pilot: scoring and summary of the local saturating-equation fit pilot.

    .venv/bin/python -m srcontrol.perturb_d_local_pilot score
    .venv/bin/python -m srcontrol.perturb_d_local_pilot summarize

score: for each set (local control, local m51-n80, local m101-n40, full-fit control restart r = 0) two scoring
invocations, each with one single-run pool per sample s80007, s80008, s80009:
  srcontrol.pooled_score --models BIOMD0000000275 BIOMD0000000891 BIOMD0000000897 BIOMD0000001023
  srcontrol.perturb_c_bm_score --models BIOMD0000001047 BIOMD0000000900
both --selection-rule relative --k 1.0 --thresholds-key-by-seed, thresholds from the configuration's
own target_error.json and data-bm/target_error.json (control and control restart r = 0: perturb-c's
control files). The scorers and the output step are used unchanged. The local runs hold hof files
only for the 14 saturating equations; pooled_score counts an equation with no hof file as not
recovered (error stored), so the mass_action equations of the scored data models are not recovered
in the local sets and only the saturating counts are read.

summarize: reads the 8 pooled_score.json files, the local runs' run_meta.json and
driver_status.json, and perturb-c's 4-restart control scores; writes runs/perturb-d/early/
local-pilot.json and local-pilot.md.

This module imports neither pysr nor roadrunner.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from srcontrol.perturb_c_models_pin import verify as verify_models_manifest

ROOT = Path(__file__).resolve().parents[1]
PY = ".venv/bin/python"
CONTROL = "runs/perturb-c/control/cd-p25-n10-m1601-no_t0_thin"
EARLY = "runs/perturb-d/early"
LOCAL = f"{EARLY}/local"
DRIVER = f"{LOCAL}/driver.py"
SEEDS = [80007, 80008, 80009]
DATA_MODELS = ["BIOMD0000000275", "BIOMD0000000891", "BIOMD0000000897", "BIOMD0000001023"]
BM_MODELS = ["BIOMD0000001047", "BIOMD0000000900"]
SAT14 = ["BIOMD0000000275:F", "BIOMD0000000275:M_C", "BIOMD0000001023:Immune_cells",
         "BIOMD0000000891:u", "BIOMD0000000891:v", "BIOMD0000000891:w", "BIOMD0000000897:E",
         "BIOMD0000001047:delta1", "BIOMD0000001047:delta2", "BIOMD0000001047:notch1",
         "BIOMD0000001047:notch2", "BIOMD0000000900:C", "BIOMD0000000900:B",
         "BIOMD0000000900:T"]


def sets() -> list[dict]:
    """The four scored sets: name, run dirs per sample (data, bm), thresholds files."""
    out = []
    for name, cdir in (("control", CONTROL), ("m51-n80", f"{EARLY}/m51-n80"),
                       ("m101-n40", f"{EARLY}/m101-n40")):
        out.append({
            "set": f"local {name}", "key": name, "config_dir": cdir, "where": "local",
            "runs_data": [f"{LOCAL}/{name}/fits/c13-rs{s - 80000}-s{s}" for s in SEEDS],
            "runs_bm": [f"{LOCAL}/{name}/fits-bm/c13-rs{s - 80000}-s{s}" for s in SEEDS],
            "thresholds_data": f"{cdir}/target_error.json",
            "thresholds_bm": f"{cdir}/data-bm/target_error.json",
            "score_data": f"{LOCAL}/{name}/score/rule-relative-k1",
            "score_bm": f"{LOCAL}/{name}/score-bm/rule-relative-k1"})
    out.append({
        "set": "full-fit control r = 0", "key": "full-fit-control-r0", "config_dir": CONTROL,
        "where": "full-fit",
        "runs_data": [f"{CONTROL}/fits/c13-rs{s - 80000}-s{s}" for s in SEEDS],
        "runs_bm": [f"{CONTROL}/fits-bm/c13-rs{s - 80000}-s{s}" for s in SEEDS],
        "thresholds_data": f"{CONTROL}/target_error.json",
        "thresholds_bm": f"{CONTROL}/data-bm/target_error.json",
        "score_data": f"{LOCAL}/full-fit-control-r0/score/rule-relative-k1",
        "score_bm": f"{LOCAL}/full-fit-control-r0/score-bm/rule-relative-k1"})
    return out


def data_provenance() -> dict:
    proc = subprocess.run([PY, "data/verify_manifest.py"], cwd=ROOT, capture_output=True,
                          text=True)
    models = verify_models_manifest()
    return {"verify_manifest_command": f"{PY} data/verify_manifest.py",
            "verify_manifest_exit_code": proc.returncode,
            "verify_manifest_output": proc.stdout.strip(),
            "manifest_hash": proc.stdout.strip().split()[-1] if proc.returncode == 0 else None,
            "models_manifest_command": "srcontrol.perturb_c_models_pin.verify()",
            "models_manifest_exit_code": models["exit_code"],
            "models_manifest_hash": models["manifest_hash"],
            "models_manifest_problems": models["problems"]}


def score_commands(s: dict) -> list[list[str]]:
    common = ["--selection-rule", "relative", "--k", "1.0", "--thresholds-key-by-seed"]
    data = [PY, "-m", "srcontrol.pooled_score"]
    for r in s["runs_data"]:
        data += ["--pool", r]
    data += ["--out", s["score_data"], "--thresholds", s["thresholds_data"]] + common
    data += ["--models"] + DATA_MODELS
    bm = [PY, "-m", "srcontrol.perturb_c_bm_score"]
    for r in s["runs_bm"]:
        bm += ["--pool", r]
    bm += ["--out", s["score_bm"], "--thresholds", s["thresholds_bm"]] + common
    bm += ["--models"] + BM_MODELS
    return [data, bm]


def cmd_score() -> int:
    for s in sets():
        for cmd, out in zip(score_commands(s), (s["score_data"], s["score_bm"])):
            (ROOT / out).mkdir(parents=True, exist_ok=True)
            print(" ".join(cmd), flush=True)
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            log = ROOT / (out + ".log")
            log.write_text(" ".join(cmd) + "\n" + proc.stdout + proc.stderr
                           + f"exit {proc.returncode}\n")
            print(proc.stdout + proc.stderr, flush=True)
            if proc.returncode != 0:
                print(f"scoring failed: exit {proc.returncode}", flush=True)
                return 1
    return 0


def tag(e: dict) -> str:
    return f"{e['model_id']}:{e['variable']}"


def sat_from(score_paths: list[str]) -> dict:
    """Per pool: recovered saturating equations with and without the output step."""
    per = {}
    for p in score_paths:
        d = json.loads((ROOT / p / "pooled_score.json").read_text())
        for pool in d["pools"]:
            ent = per.setdefault(pool["pool"], {"sat_eqs": [], "with": [], "without": [],
                                                "no_hof": [], "fp_flagged": []})
            for e in pool["equations"]:
                if e["kinetic_class"] != "saturating":
                    continue
                ent["sat_eqs"].append(tag(e))
                if e["with"]["verdict"]:
                    ent["with"].append(tag(e))
                if e["without"]["verdict"]:
                    ent["without"].append(tag(e))
                if e["pooled_front_size"] == 0:
                    ent["no_hof"].append(tag(e))
            ent["fp_flagged"] += [t for t in pool["false_positive_flagged"] if t in SAT14]
    for k, ent in per.items():
        if sorted(ent["sat_eqs"]) != sorted(SAT14):
            raise SystemExit(f"{k}: scored saturating equations {ent['sat_eqs']} differ from the 14")
    return per


def order14(tags: list[str]) -> list[str]:
    return [t for t in SAT14 if t in tags]


def run_record(run_dir: str) -> dict:
    m = json.loads((ROOT / run_dir / "run_meta.json").read_text())
    walls = [e.get("wall_time_s") for e in m["equations"]]
    return {"run": run_dir, "status": m.get("status"), "random_state": m["random_state"],
            "sample": m["sample"]["path"], "sample_seed": m["sample"]["seed"],
            "julia_nthreads": m["threads"].get("julia_nthreads"),
            "PYTHON_JULIACALL_THREADS": m["threads"].get("PYTHON_JULIACALL_THREADS"),
            "threads_source": m["threads"].get("source"),
            "import_pysr_s": m["timing"].get("import_pysr_s"),
            "warmup_fit_s": m["timing"].get("warmup_fit_s"),
            "equations_fitted": m["timing"].get("equations_fitted"),
            "wall_time_s_total_equations": m["timing"].get("wall_time_s_total_equations"),
            "equation_wall_s": {f"{e['model_id']}:{e['variable']}": e.get("wall_time_s")
                                for e in m["equations"]},
            "errors": m.get("errors"), "config_sha256_file": m["config"]["sha256_file"],
            "manifest_hash": m["manifest_hash"], "n_equation_walls": len(walls)}


def draw_stream() -> dict:
    models = json.loads((ROOT / "data/models.json").read_text())["models"]
    gate = json.loads((ROOT / "runs/perturb-c/models/candidates_gate.json").read_text())
    idx = {m["model_id"]: i for i, m in enumerate(models)}
    out = {mid: {"spawn_count": 20, "child_index": idx[mid],
                 "rule": "SeedSequence(8000j).spawn(20) child i, i = data/models.json index"}
           for mid in DATA_MODELS}
    for mid in BM_MODELS:
        out[mid] = {"spawn_count": 27, "child_index": 20 + gate["order"].index(mid),
                    "rule": "SeedSequence(8000j).spawn(27) child 20 + i, i = candidates_gate.json order"}
    return out


def cmd_summarize() -> int:
    prov_rec = data_provenance()
    status = json.loads((ROOT / LOCAL / "driver_status.json").read_text())
    walls = {(c["seed"], c["config"], c["group"]): c for c in status["calls"]}
    result = {"written_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "commands": {"fits": ("JULIA_NUM_GC_THREADS=1 .venv/bin/python -u "
                                    f"{DRIVER} (one process, 9 runs x 2 calls)"),
                           "score": ".venv/bin/python -m srcontrol.perturb_d_local_pilot score",
                           "summarize": ".venv/bin/python -m srcontrol.perturb_d_local_pilot summarize"},
              "data_provenance": prov_rec,
              "random_seeds": {"root_seed": "8000j, j in {7, 8, 9}", "P": 25.0, "scale": 1.0,
                     "draw_stream_child": draw_stream(),
                     "pysr_random_state": "j (r = 0) for every run"},
              "equations": SAT14,
              "equations_note": ("the 14 saturating equations of the 10-model set: data/models.json "
                                 "denominator_species non-empty for 156/229/275/292/413/1023/891/897 "
                                 "and candidates_gate.json records for 1047/900; confirmed before fitting"),
              "missing_hof_handling": ("local runs hold hof files for the 14 saturating equations "
                                       "only; pooled_score counts the unfitted mass_action equations "
                                       "of 275/891/897/1023 as not recovered (error 'no hall of fame "
                                       "file in any member'); only saturating counts are read, and "
                                       "every scored saturating equation had a hof file"),
              "order": status["order"], "driver_started_at": status.get("started_at"),
              "driver_ended_at": status.get("ended_at"), "sets": {}}
    for s in sets():
        per = sat_from([s["score_data"], s["score_bm"]])
        cmds = [" ".join(c) for c in score_commands(s)]
        rec = {"set": s["set"], "where": s["where"], "thresholds": [s["thresholds_data"],
                                                                    s["thresholds_bm"]],
               "score_commands": cmds, "score_outputs": [s["score_data"], s["score_bm"]],
               "per_sample": {}}
        for seed, rd, rb in zip(SEEDS, s["runs_data"], s["runs_bm"]):
            ent = per[f"s{seed}"]
            row = {"with_output_step": len(ent["with"]), "without_output_step": len(ent["without"]),
                   "of": 14, "recovered_with": order14(ent["with"]),
                   "recovered_without": order14(ent["without"]),
                   "not_recovered_with": [t for t in SAT14 if t not in ent["with"]],
                   "saturating_without_hof": ent["no_hof"],
                   "false_positive_flagged": ent["fp_flagged"],
                   "root_seed": seed, "random_state": seed - 80000}
            if s["where"] == "local":
                runs = {g: run_record(r) for g, r in (("data", rd), ("data-bm", rb))}
                for g in runs:
                    c = walls[(seed, s["key"], g)]
                    runs[g].update({"command": c["command_equivalent"],
                                    "executed_as": c["executed_as"],
                                    "started_at": c["started_at"], "ended_at": c["ended_at"],
                                    "call_wall_s": c["wall_s"], "exit_code": c["exit_code"]})
                row["runs"] = runs
                row["run_wall_s"] = sum(runs[g]["call_wall_s"] for g in runs)
                row["julia_nthreads"] = sorted({runs[g]["julia_nthreads"] for g in runs})
            else:
                row["runs"] = {"data": rd, "data-bm": rb,
                               "julia_nthreads": 30, "threads_source": "run_meta.json (30 allocated CPUs)"}
            rec["per_sample"][f"s{seed}"] = row
        rec["sum_with"] = sum(r["with_output_step"] for r in rec["per_sample"].values())
        rec["sum_without"] = sum(r["without_output_step"] for r in rec["per_sample"].values())
        rec["of"] = 42
        result["sets"][s["key"]] = rec

    # 4-restart pooled control counts (perturb-c), saturating class
    four = {}
    for sub in ("score", "score-bm"):
        d = json.loads((ROOT / CONTROL / sub / "rule-relative-k1/pooled_score.json").read_text())
        for pool in d["pools"]:
            f = four.setdefault(pool["pool"], {"with": [], "without": []})
            for e in pool["equations"]:
                if e["kinetic_class"] == "saturating" and tag(e) in SAT14:
                    if e["with"]["verdict"]:
                        f["with"].append(tag(e))
                    if e["without"]["verdict"]:
                        f["without"].append(tag(e))
    result["full_fit_control_4_restart_pooled"] = {
        "label": "4-restart full-fit values (perturb-c control, rs j, j+10, j+20, j+30 pooled)",
        "source": [f"{CONTROL}/score/rule-relative-k1/pooled_score.json",
                   f"{CONTROL}/score-bm/rule-relative-k1/pooled_score.json"],
        "per_sample": {k: {"with_output_step": len(v["with"]),
                           "without_output_step": len(v["without"]),
                           "recovered_with": order14(v["with"])} for k, v in four.items()},
        "sum_with": sum(len(v["with"]) for v in four.values()),
        "sum_without": sum(len(v["without"]) for v in four.values()), "of": 42}

    ctrl = result["sets"]["control"]["per_sample"]
    comp = {}
    for name in ("m51-n80", "m101-n40"):
        cfg = result["sets"][name]["per_sample"]
        comp[name] = {k: {"control_only": [t for t in ctrl[k]["recovered_with"]
                                           if t not in cfg[k]["recovered_with"]],
                          "config_only": [t for t in cfg[k]["recovered_with"]
                                          if t not in ctrl[k]["recovered_with"]]}
                      for k in ctrl}
    result["comparison_with_output_step_local"] = comp
    full = result["sets"]["full-fit-control-r0"]["per_sample"]
    result["local_vs_full_fit_control_r0"] = {
        k: {"local_only": [t for t in ctrl[k]["recovered_with"] if t not in full[k]["recovered_with"]],
            "full_fit_only": [t for t in full[k]["recovered_with"] if t not in ctrl[k]["recovered_with"]]}
        for k in ctrl}
    run_walls = [r["run_wall_s"] for s in ("control", "m51-n80", "m101-n40")
                 for r in result["sets"][s]["per_sample"].values()]
    threads = sorted({t for s in ("control", "m51-n80", "m101-n40")
                      for r in result["sets"][s]["per_sample"].values() for t in r["julia_nthreads"]})
    result["local_runs"] = {"n_runs": len(run_walls), "julia_nthreads": threads,
                            "run_wall_s_median": statistics.median(run_walls),
                            "run_wall_s_min": min(run_walls), "run_wall_s_max": max(run_walls),
                            "full_fit_julia_nthreads": 30,
                            "note": ("run wall = data call + data-bm call of the driver, each "
                                     "including srcontrol.fit's warm-up fit; the first call of the "
                                     "process includes the Julia compile")}
    result["local_counts_use"] = "local counts rank configurations only; they do not decide the control criteria"
    (ROOT / EARLY / "local-pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    (ROOT / EARLY / "local-pilot.md").write_text(render_md(result))
    print(json.dumps({k: [result["sets"][k]["per_sample"][f"s{s}"]["with_output_step"]
                          for s in SEEDS] + [result["sets"][k]["sum_with"]]
                      for k in result["sets"]}))
    return 0


def render_md(r: dict) -> str:
    L = ["# Early-window local saturating-equation fit pilot", "",
         f"Data provenance: data/ manifest_hash `{r['data_provenance']['manifest_hash']}` (exit "
         f"{r['data_provenance']['verify_manifest_exit_code']}); runs/perturb-c/models/ "
         f"`{r['data_provenance']['models_manifest_hash']}` "
         f"(exit {r['data_provenance']['models_manifest_exit_code']}). "
         f"Random seeds: root seed 8000j, P = 25, scale 1, PySR random_state j (r = 0); "
         "draw-stream children in local-pilot.json.", "",
         "Fits: c13 unchanged, 14 saturating equations (7 data/models.json, 7 BIOMD0000001047/900), "
         f"one process: `{r['commands']['fits']}`. Order: {', '.join(r['order'])}.", "",
         "Scoring: each (set, sample) is a single-run pool; `srcontrol.pooled_score` (--models "
         + " ".join(DATA_MODELS) + ") and `srcontrol.perturb_c_bm_score` (--models "
         + " ".join(BM_MODELS) + "), --selection-rule relative --k 1.0 --thresholds-key-by-seed, "
         "thresholds from the set's own target-error files. " + r["missing_hof_handling"] + ".", "",
         "## Recovered saturating equations (of 14 per sample)", "",
         "| set | s80007 with / without | s80008 with / without | s80009 with / without | sum with / without (of 42) |",
         "|---|---|---|---|---|"]
    for k, s in r["sets"].items():
        ps = s["per_sample"]
        L.append(f"| {s['set']} | " + " | ".join(
            f"{ps[f's{x}']['with_output_step']} / {ps[f's{x}']['without_output_step']}"
            for x in SEEDS) + f" | {s['sum_with']} / {s['sum_without']} |")
    h = r["full_fit_control_4_restart_pooled"]
    L.append("| full-fit control, 4-restart pooled (perturb-c) | " + " | ".join(
        f"{h['per_sample'][f's{x}']['with_output_step']} / {h['per_sample'][f's{x}']['without_output_step']}"
        for x in SEEDS) + f" | {h['sum_with']} / {h['sum_without']} |")
    L += ["", "## Equations not recovered (with output step)", ""]
    for k, s in r["sets"].items():
        for x in SEEDS:
            L.append(f"- {s['set']} s{x}: " + (", ".join(s["per_sample"][f"s{x}"]["not_recovered_with"])
                                                or "none"))
    L += ["", "## Local control versus each configuration (with output step)", ""]
    for name, c in r["comparison_with_output_step_local"].items():
        for x in SEEDS:
            e = c[f"s{x}"]
            L.append(f"- {name} s{x}: control only: {', '.join(e['control_only']) or 'none'}; "
                     f"{name} only: {', '.join(e['config_only']) or 'none'}")
    L += ["", "## Local control versus full-fit control r = 0 (with output step)", ""]
    for x in SEEDS:
        e = r["local_vs_full_fit_control_r0"][f"s{x}"]
        L.append(f"- s{x}: local only: {', '.join(e['local_only']) or 'none'}; "
                 f"full-fit only: {', '.join(e['full_fit_only']) or 'none'}")
    L += ["", "## Runs", "", "| sample | set | Julia threads | data call s | data-bm call s | run wall s | exit codes |",
          "|---|---|---|---|---|---|---|"]
    for x in SEEDS:
        for k in ("control", "m51-n80", "m101-n40"):
            p = r["sets"][k]["per_sample"][f"s{x}"]
            ru = p["runs"]
            L.append(f"| s{x} | {k} | {', '.join(map(str, p['julia_nthreads']))} | "
                     f"{ru['data']['call_wall_s']:.0f} | {ru['data-bm']['call_wall_s']:.0f} | "
                     f"{p['run_wall_s']:.0f} | {ru['data']['exit_code']}, {ru['data-bm']['exit_code']} |")
    lr = r["local_runs"]
    L += ["", f"Median run wall {lr['run_wall_s_median']:.0f} s (min {lr['run_wall_s_min']:.0f}, "
          f"max {lr['run_wall_s_max']:.0f}); {lr['note']}. full-fit runs used 30 Julia threads.", "",
          "Fit commands (each executed in the driver process as <module>.main(argv)):", ""]
    for x in SEEDS:
        for k in ("control", "m51-n80", "m101-n40"):
            for g in ("data", "data-bm"):
                L.append(f"- `{r['sets'][k]['per_sample'][f's{x}']['runs'][g]['command']}`")
    L += ["", "Scoring commands:", ""]
    for s in r["sets"].values():
        for c in s["score_commands"]:
            L.append(f"- `{c}`")
    L += ["", r["local_counts_use"] + ".", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmds = {"score": cmd_score, "summarize": cmd_summarize}
    if len(argv) != 1 or argv[0] not in cmds:
        print(__doc__)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    raise SystemExit(main())
