"""perturb-e: generate the 45 declared ladder levels of the six axes on the adopted control
fd8-m201, each with its own target error and residual structure.

    .venv/bin/python -m srcontrol.perturb_e_axes_gen run [--axis <axis> ...]
        # for every level of runs/perturb-e/axes/<axis>/ladder.json (axes n, p, m, noise, window,
        # estimator in that order): runs the level's ladder.json generation_command unchanged as a
        # subprocess (srcontrol.perturb_e_axes write for n, m, noise, estimator;
        # srcontrol.perturb_e_axes_int generate for p, window; roadrunner is imported only in the
        # latter subprocesses), then writes the level's target_error.json, data-bm/target_error.json
        # and target_error_structure.json in this process (no roadrunner, no pysr); finally
        # runs/perturb-e/axes/generation.json.

Generation. The level directory <axis>/<level>/{data,data-bm}/s<seed>/ and level.json are written by
the generator modules, imported by no code here and run unchanged in their own processes. Before a
level is written: the axis's ladder.json exists and its mtime is before the start of the level's
generation, and the level directory does not exist (the ladder therefore predates the level).
After it: level.json command equals the ladder's generation_command, level.json and the level
directory were created after the ladder's mtime, rows per equation equal the ladder's, and the
random-seed fields (root seeds, draw-stream child per model, kept draw indices; scale 1/d for p;
noise seed per (seed, model) for noise) are present in level.json. A level directory whose level.json
exists with the same command (an earlier run of this module) is not regenerated.

Target error (the path the control fd8-m201 used, srcontrol/perturb_e_m201.py candidates step):
srcontrol.perturb_d_target_error.process_new_config, imported unchanged, with its SCREEN_ROOT rebound
to runs/perturb-e/axes/<axis> in this process only: srcontrol.perturb_c_target_error.compute_level for
data, srcontrol.perturb_c_bm_control.target_error for data-bm (level_dir and axis fields overridden by
process_new_config), the structure file in the layout of
runs/perturb-e/control/fd8-m201/target_error_structure.json. Post-processing as
srcontrol.perturb_e_m201.postprocess_te (models manifest, row_set; the structure file gains
even_spread_reference_retained_rows = 1/(retained times per replicate)), plus, in the structure
file, per-class statistics (srcontrol.perturb_e_pilot.block_stats with the two even-spread counts read
against 1/(retained times per replicate)), rows per equation, and draws / failures / replicates for
every model with a failure. Target error is a reported statistic and informs no choice; it reads
deposited_rhs only through those unchanged modules.

Data provenance: data/verify_manifest.py and the runs/perturb-c/models/ manifest
(srcontrol.perturb_d_screen.manifests) at start and end, recorded in generation.json and every
target-error file. Random seeds in each level.json (written by the generators; checked here).
Script sha256: generation.json records the sha256 of this module, of the generator modules
(srcontrol/perturb_e_axes.py, perturb_e_axes_int.py), of the target-error modules and of every
srcontrol module loaded by this process (the estimator code srcontrol/perturb_e_m201.py,
perturb_e_pilot.py and estimate.py among them).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_e_m201 as m2               # imported unchanged; asserts no pysr/roadrunner

pp, pc, ps, lv, li, te = m2.pp, m2.pc, m2.ps, m2.lv, m2.li, m2.te

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

MODULE = "srcontrol/perturb_e_axes_gen.py"
REPO_ROOT = m2.REPO_ROOT
AXES_ROOT = pc.RUNS_E / "axes"
GENERATION = AXES_ROOT / "generation.json"
CONTROL = pc.CONTROL / "fd8-m201"
AXES = ("n", "p", "m", "noise", "window", "estimator")
EXPECTED_LEVELS = {"n": 7, "p": 7, "m": 7, "noise": 8, "window": 8, "estimator": 8}
GENERATOR = {"n": "srcontrol/perturb_e_axes.py", "m": "srcontrol/perturb_e_axes.py",
             "noise": "srcontrol/perturb_e_axes.py", "estimator": "srcontrol/perturb_e_axes.py",
             "p": "srcontrol/perturb_e_axes_int.py", "window": "srcontrol/perturb_e_axes_int.py"}
CMD_PREFIX = {"srcontrol/perturb_e_axes.py": ".venv/bin/python -m srcontrol.perturb_e_axes write ",
              "srcontrol/perturb_e_axes_int.py":
                  ".venv/bin/python -m srcontrol.perturb_e_axes_int generate "}
ROOT_SEEDS = tuple(m2.ROOT_SEEDS)
N_PAIRS = pp.N_PAIRS                                 # 111
N_CLASS = pp.N_CLASS                                 # 69 / 42
E_BAR = pp.E_BAR                                     # 0.05
ALL_MODELS = list(m2.DATA_MODELS) + list(m2.BM_MODELS)
GROUPS = ("data", "data-bm")
TE_FILES = ("target_error.json", "data-bm/target_error.json", "target_error_structure.json")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_epoch(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def loaded_module_hashes() -> dict:
    out = {MODULE: ps.sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[ps.rel(Path(f))] = ps.sha256_file(Path(f))
    return out


# ---------------------------------------------------------------------------------------------
# Generation (subprocess per level; this process never imports roadrunner)
# ---------------------------------------------------------------------------------------------


def load_ladder(axis: str) -> tuple[Path, dict]:
    path = AXES_ROOT / axis / "ladder.json"
    if not path.exists():
        raise SystemExit(f"{ps.rel(path)} missing: a ladder is declared before any level of its "
                         "axis is written")
    doc = json.loads(path.read_text())
    if doc.get("axis") != axis or len(doc["levels"]) != EXPECTED_LEVELS[axis]:
        raise SystemExit(f"{ps.rel(path)}: axis or level count differs from {EXPECTED_LEVELS[axis]}")
    for lev in doc["levels"]:
        cmd = lev["generation_command"]
        if not cmd.startswith(CMD_PREFIX[GENERATOR[axis]]) or f"--axis {axis} " not in cmd:
            raise SystemExit(f"{ps.rel(path)} {lev['level_name']}: generation_command {cmd!r} is not "
                             f"a {GENERATOR[axis]} command for axis {axis}")
        if lev["level_name"] in ("pilot",) or "/" in lev["level_name"]:
            raise SystemExit(f"{ps.rel(path)}: invalid level name {lev['level_name']!r}")
    return path, doc


def run_generator(cmd: str) -> dict:
    argv = shlex.split(cmd)
    exe = REPO_ROOT / argv[0]                        # .venv/bin/python, resolved at the repo root
    if argv[0] != ".venv/bin/python" or not exe.exists():
        raise SystemExit(f"generation command does not start with .venv/bin/python: {cmd!r}")
    t0 = time.time()
    proc = subprocess.run([str(exe)] + argv[1:], cwd=REPO_ROOT, capture_output=True, text=True)
    return {"command": cmd, "argv": argv, "exit_code": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout_lines": proc.stdout.splitlines(), "stderr_tail": proc.stderr.splitlines()[-20:]}


def random_seeds_check(axis: str, level: dict, ladder_value) -> dict:
    seeds = level.get("random_seeds") or {}
    kept = seeds.get("kept_draw_indices") or {}
    children = seeds.get("draw_stream_children") or {}
    out = {"root_seeds": seeds.get("root_seeds") == list(ROOT_SEEDS),
           "draw_stream_children": sorted(children) == sorted(ALL_MODELS)
           and all({"spawn_count", "child_index"} <= set(v) for v in children.values()),
           "kept_draw_indices": sorted(kept) == [f"s{s}" for s in ROOT_SEEDS]
           and all(sorted(v) == sorted(ALL_MODELS) for v in kept.values())}
    if axis == "p":
        out["scale_1_over_d"] = (float(seeds.get("scale")) == 1.0 / float(ladder_value)
                                 and float(level.get("scale")) == 1.0 / float(ladder_value))
    if axis == "noise":
        ns = seeds.get("noise_seeds") or {}
        out["noise_seed_per_sample_model"] = (sorted(ns) == sorted(f"{s}:{m}" for s in ROOT_SEEDS
                                                                    for m in ALL_MODELS)
                                              and all({"entropy", "spawn_key"} <= set(v)
                                                      for v in ns.values()))
    out["pass"] = all(out.values())
    return out


def value_matches(axis: str, level: dict, ladder_value) -> bool:
    v = level.get("value")
    if axis in ("p", "window"):
        return float(level["d"]) == float(ladder_value) and float(v["d"]) == float(ladder_value)
    if axis == "noise":
        return float(v) == float(ladder_value)
    return int(v) == int(ladder_value) and float(v) == float(ladder_value)


def draw_totals(level: dict) -> dict:
    tot = {"draws": 0, "failures": 0, "replicates": 0}
    per_292 = {}
    for key in ("samples", "samples_bm"):
        for sk, s in level[key].items():
            for mid, r in s["per_model"].items():
                for k in tot:
                    tot[k] += int(r[k])
                if mid == "BIOMD0000000292":
                    per_292[sk] = [int(r["draws"]), int(r["failures"]), int(r["replicates"])]
    mwf = level.get("models_with_failures") or []
    tot["failures_integrated_at_level"] = (
        sum(int(f.get("failures_integrated_at_level", f["failures"])) for f in mwf))
    tot["models_with_failures"] = [
        {k: f[k] for k in ("seed", "model_id", "draws", "failures", "replicates",
                           "failures_integrated_at_level", "failed_draw_indices") if k in f}
        for f in mwf]
    tot["BIOMD0000000292_draws_failures_replicates"] = per_292
    tot["rule"] = ("sums over 3 seeds x 10 models of level.json samples / samples_bm per_model draws "
                   "(draws consumed), failures (failed draws; axis window also counts the control's "
                   "rejected draws, drawn and not integrated) and replicates; "
                   "failures_integrated_at_level sums models_with_failures entries (axis window: "
                   "draws that raised a CVODE error at the level; other axes: all failures)")
    return tot


def ladder_order_check(ladder_path: Path, level_dir: Path, t_gen_start: float) -> dict:
    lm = ladder_path.stat().st_mtime
    st = level_dir.stat()
    birth = getattr(st, "st_birthtime", None)
    lj = (level_dir / "level.json").stat().st_mtime
    out = {"ladder": ps.rel(ladder_path), "ladder_mtime_utc": iso_epoch(lm),
           "generation_start_utc": iso_epoch(t_gen_start),
           "level_dir_birthtime_utc": iso_epoch(birth) if birth is not None else None,
           "level_json_mtime_utc": iso_epoch(lj),
           "ladder_before_generation_start": lm < t_gen_start,
           "ladder_before_level_dir": (birth > lm) if birth is not None else None,
           "ladder_before_level_json": lj > lm}
    out["pass"] = bool(out["ladder_before_generation_start"] and out["ladder_before_level_json"]
                       and out["ladder_before_level_dir"] is not False)
    return out


# ---------------------------------------------------------------------------------------------
# Target error and structure (this process; the fd8-m201 candidates-step path)
# ---------------------------------------------------------------------------------------------


def rows_check(level_dir: Path, rows_expected: int) -> dict:
    n, bad = 0, []
    for f in (level_dir / "target_error.json", level_dir / "data-bm" / "target_error.json"):
        d = json.loads(f.read_text())
        for sk, s in d["samples"].items():
            for r in s["equations"]:
                n += 1
                if int(r["rows"]) != rows_expected:
                    bad.append(f"{sk} {r['model_id']}:{r['variable']} rows {r['rows']}")
    if n != N_PAIRS or bad:
        raise SystemExit(f"{ps.rel(level_dir)}: {n} pairs; rows per equation differ from "
                         f"{rows_expected}: {bad[:5]}")
    return {"pairs": n, "rows_per_equation": rows_expected, "all_equal": True}


def block_stats(rows: list[dict], even: float) -> dict:
    s = pp.block_stats(rows)
    sf = [r["share_first"] for r in rows if r["share_first"] is not None]
    sl = [r["share_last"] for r in rows if r["share_last"] is not None]
    s["count_share_first_gt_even"] = int(sum(1 for v in sf if v > even))
    s["count_share_last_gt_even"] = int(sum(1 for v in sl if v > even))
    return s


def level_stats(rows: list[dict], t_per: int) -> dict:
    even = 1.0 / t_per
    return {"overall": block_stats(rows, even),
            "mass_action": block_stats([r for r in rows if r["kinetic_class"] == "mass_action"], even),
            "saturating": block_stats([r for r in rows if r["kinetic_class"] == "saturating"], even),
            "even_spread_reference": even,
            "even_spread_reference_rule": f"1 / (retained times per replicate) = 1/{t_per}",
            "quantile_method": "medians numpy.median; quartiles numpy.percentile, linear "
                               "interpolation (srcontrol.perturb_e_pilot.block_stats)",
            "fields": {"e": "||y - f_dep(X)|| / ||y|| over the pair's rows",
                       "share_first": "share of the squared residual at the first retained time",
                       "share_last": "share at the last retained time",
                       "lag1": "lag-1 autocorrelation of the residual within a replicate "
                               "(srcontrol.estimate.residual_statistics)"}}


def postprocess(level_dir: Path, level: dict, vm: dict, mm: dict, stats: dict,
                dfr: dict, axis: str, ladder_entry: dict) -> None:
    t_per = int(level["times_per_replicate"])
    rs = level.get("row_set") or {}
    row_set = {"name": rs.get("name"), "rule": rs.get("rule"), "times_per_replicate": t_per,
               "rows_per_equation": int(level["rows_per_equation"]),
               "source": f"{ps.rel(level_dir)}/level.json row_set"}
    for rel_f in TE_FILES:
        p = level_dir / rel_f
        d = json.loads(p.read_text())
        d["models_manifest_hash"] = mm["manifest_hash"]
        d["models_manifest_verify_exit_code"] = mm["exit_code"]
        d["row_set"] = row_set
        if rel_f == "target_error_structure.json":
            d["even_spread_reference_retained_rows"] = {
                "value": 1.0 / t_per,
                "rule": f"1 / (number of retained times per replicate) = 1/{t_per}",
                "note": (f"pooled.even_spread_reference is process_new_config's 1/(M - 1) with "
                         f"level.json M = {level['M']} (the grid size), left as computed; the "
                         f"reading against 1/{t_per} is in stats")}
            d["axis"] = axis
            d["level_name"] = level["level_name"]
            d["ladder_value"] = ladder_entry["value"]
            d["rows_per_equation"] = int(level["rows_per_equation"])
            d["times_per_replicate"] = t_per
            d["stats"] = stats
            d["draws_failures_replicates"] = dfr
            d["target_error_use"] = "reported statistic only; informs no choice"
        ps.write_json(p, d)


def target_error(axis: str, name: str, level_dir: Path, level: dict, ladder_entry: dict,
                 classes: dict, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    t0 = time.time()
    root_orig = te.SCREEN_ROOT
    te.SCREEN_ROOT = AXES_ROOT / axis
    try:
        pooled = te.process_new_config(name, vm, mm, hashes,
                                       f"{command} ({axis}/{name} target-error files)")
    finally:
        te.SCREEN_ROOT = root_orig
    rc = rows_check(level_dir, int(ladder_entry["rows_per_equation"]))
    rows, pooled_read = pp.read_pairs(level_dir, classes)
    stats = level_stats(list(rows.values()), int(level["times_per_replicate"]))
    a, b, c = stats["overall"]["median_e"], pooled["median_e"], pooled_read["median_e"]
    same = (a == b == c) or all(x is None or (isinstance(x, float) and np.isnan(x))
                                for x in (a, b, c))
    if not same:
        raise SystemExit(f"{axis}/{name}: median e differs from process_new_config's pooled value "
                         f"({a}, {b}, {c})")
    dfr = draw_totals(level)
    postprocess(level_dir, level, vm, mm, stats, dfr, axis, ladder_entry)
    st = json.loads((level_dir / "target_error_structure.json").read_text())
    if st["n_pairs"] != N_PAIRS or len(st["per_pair"]) != N_PAIRS:
        raise SystemExit(f"{axis}/{name}: structure file has {len(st['per_pair'])} pairs")
    return {"rows_check": rc, "stats": stats, "pooled": pooled, "dfr": dfr,
            "wall_s": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def compact_stats(stats: dict) -> dict:
    out = {}
    for c in ("overall", "mass_action", "saturating"):
        s = stats[c]
        out[c] = {k: s[k] for k in ("n", "median_e", "q25_e", "q75_e", "count_e_le_0.05",
                                    "count_lag1_neg", "median_lag1", "median_share_first",
                                    "median_share_last", "count_share_first_gt_even",
                                    "count_share_last_gt_even", "nonfinite_e")}
    out["even_spread_reference"] = stats["even_spread_reference"]
    return out


def process_level(axis: str, lev: dict, ladder_path: Path, ladder_sha: str, classes: dict,
                  vm: dict, mm: dict, hashes: dict, command: str, prev: dict | None) -> dict:
    name, cmd = lev["level_name"], lev["generation_command"]
    level_dir = AXES_ROOT / axis / name
    gen = None
    if (level_dir / "level.json").exists():
        old = json.loads((level_dir / "level.json").read_text())
        if old.get("command") != cmd:
            raise SystemExit(f"{ps.rel(level_dir)}/level.json exists with command "
                             f"{old.get('command')!r}; not overwritten")
        generated_now = False
        gen = (prev or {}).get("generation")
        t_gen_start = (datetime.strptime(gen["started_at_utc"], "%Y-%m-%dT%H:%M:%S.%fZ")
                       .replace(tzinfo=timezone.utc).timestamp()) if gen else ladder_path.stat().st_mtime + 1e-6
        print(f"{axis}/{name}: level.json exists (same command); not regenerated", flush=True)
    else:
        if level_dir.exists():
            raise SystemExit(f"{ps.rel(level_dir)} exists without level.json; not overwritten")
        if not ladder_path.exists():
            raise SystemExit(f"{ps.rel(ladder_path)} missing")
        t_gen_start = time.time()
        if not ladder_path.stat().st_mtime < t_gen_start:
            raise SystemExit(f"{ps.rel(ladder_path)} does not predate {axis}/{name}")
        gen = run_generator(cmd)
        gen["started_at_utc"] = iso_epoch(t_gen_start)
        generated_now = True
        tail = gen["stdout_lines"][-1] if gen["stdout_lines"] else ""
        print(f"{axis}/{name}: generator exit {gen['exit_code']} wall {gen['wall_s']} s; {tail}",
              flush=True)
        if gen["exit_code"] != 0:
            raise SystemExit(f"{axis}/{name}: generator exit {gen['exit_code']}: "
                             + "\n".join(gen["stderr_tail"]))
    level = json.loads((level_dir / "level.json").read_text())
    order = ladder_order_check(ladder_path, level_dir, t_gen_start)
    if not order["pass"]:
        raise SystemExit(f"{axis}/{name}: ladder does not predate the level {order}")
    for seed in ROOT_SEEDS:
        for grp in GROUPS:
            if not (level_dir / grp / f"s{seed}" / "meta.json").exists():
                raise SystemExit(f"{axis}/{name}: {grp}/s{seed}/meta.json missing")
    checks = {"command_equals_ladder": level.get("command") == cmd,
              "value_equals_ladder": value_matches(axis, level, lev["value"]),
              "rows_per_equation_equals_ladder": int(level["rows_per_equation"])
              == int(lev["rows_per_equation"]),
              "rows_per_equation_equals_N_times_T": int(level["rows_per_equation"])
              == int(level["N"]) * int(level["times_per_replicate"]),
              "selection_check_ok": bool(level["selection_check"]["ok"]),
              "equations_37": int(level["equations"]) == 37,
              "manifest_hash": level.get("manifest_hash") == vm["manifest_hash"],
              "models_manifest_hash": level.get("models_manifest_hash") == mm["manifest_hash"]}
    seeds_check = random_seeds_check(axis, level, lev["value"])
    checks["random_seeds"] = seeds_check["pass"]
    if not all(checks.values()):
        raise SystemExit(f"{axis}/{name}: level checks failed {checks} {seeds_check}")
    tres = target_error(axis, name, level_dir, level, lev, classes, vm, mm, hashes, command)
    s = tres["stats"]
    print(f"{axis}/{name}: rows/eq {level['rows_per_equation']}; median e "
          f"{s['overall']['median_e']:.3e} (ma {s['mass_action']['median_e']:.3e}, sat "
          f"{s['saturating']['median_e']:.3e}); e<=0.05 {s['overall']['count_e_le_0.05']}; "
          f"draws/failures/replicates {tres['dfr']['draws']}/{tres['dfr']['failures']}/"
          f"{tres['dfr']['replicates']}; te {tres['wall_s']} s", flush=True)
    return {
        "axis": axis, "level_name": name, "dir": ps.rel(level_dir),
        "value": lev["value"], "level_json_value": level["value"],
        "severity": lev.get("severity"), "range_limit": lev.get("range_limit"),
        "generation_command": cmd, "generator_module": GENERATOR[axis],
        "generated_in_this_run": generated_now,
        "generation": gen if generated_now else (gen or {"note": "generated by an earlier run"}),
        "ladder": {"file": ps.rel(ladder_path), "file_sha256": ladder_sha},
        "ladder_predates_level": order,
        "N": int(level["N"]), "M": int(level["M"]),
        "times_per_replicate": int(level["times_per_replicate"]),
        "rows_per_equation": int(level["rows_per_equation"]),
        "rows_per_equation_ladder": int(lev["rows_per_equation"]),
        "rows_check_target_error": tres["rows_check"],
        "level_checks": checks, "random_seeds_check": seeds_check,
        "draws_failures_replicates": tres["dfr"],
        "target_error": compact_stats(tres["stats"]),
        "target_error_wall_s": tres["wall_s"],
        "files_sha256": {f: ps.sha256_file(level_dir / f) for f in ("level.json",) + TE_FILES},
        "bytes": ps.dir_bytes(level_dir),
    }


def run(axes: Sequence[str], command: str) -> int:
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    t_start = time.time()
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest exit {mm['exit_code']} {mm['manifest_hash']}", flush=True)
    import srcontrol.perturb_c_bm_fit  # noqa: F401  (loaded before hashing, as perturb_e_m201)
    import srcontrol.perturb_c_fit  # noqa: F401
    assert "pysr" not in sys.modules
    ladders = {a: load_ladder(a) for a in axes}
    hashes = loaded_module_hashes()
    classes = pp.kinetic_classes(li.model_specs())
    prev_doc = json.loads(GENERATION.read_text()) if GENERATION.exists() else {"levels": []}
    prev = {(e["axis"], e["level_name"]): e for e in prev_doc.get("levels", [])}
    results = dict(prev)
    for axis in axes:
        ladder_path, ladder = ladders[axis]
        ladder_sha = ps.sha256_file(ladder_path)
        for lev in ladder["levels"]:
            key = (axis, lev["level_name"])
            results[key] = process_level(axis, lev, ladder_path, ladder_sha, classes, vm, mm,
                                         hashes, command, prev.get(key))
        if ps.sha256_file(ladder_path) != ladder_sha:
            raise SystemExit(f"{ps.rel(ladder_path)} changed during generation")
    vm2, mm2 = ps.manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    ordered = [results[(a, lev["level_name"])] for a in AXES if (AXES_ROOT / a / "ladder.json").exists()
               for lev in json.loads((AXES_ROOT / a / "ladder.json").read_text())["levels"]
               if (a, lev["level_name"]) in results]
    per_axis = {a: [e["level_name"] for e in ordered if e["axis"] == a] for a in AXES}
    complete = all(len(per_axis[a]) == EXPECTED_LEVELS[a] for a in AXES)
    level_bytes = sum(e["bytes"] for e in ordered)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    doc = {
        "module": MODULE, "command": command, "written_at_utc": now_utc(),
        "control": ps.rel(CONTROL),
        "levels_count": len(ordered), "complete_45": complete and len(ordered) == 45,
        "levels_per_axis": {a: len(v) for a, v in per_axis.items()}, "level_names": per_axis,
        "rule": ("each level written by its ladder.json generation_command (unchanged generator "
                 "module, own process), after a check that the axis's ladder.json exists and "
                 "predates it; target error, data-bm target error and residual structure "
                 "written by srcontrol.perturb_d_target_error.process_new_config (SCREEN_ROOT "
                 "rebound to runs/perturb-e/axes/<axis> in this process) and post-processed as "
                 "srcontrol.perturb_e_m201.postprocess_te, with per-class statistics against "
                 "1/(retained times per replicate)"),
        "target_error_use": "reported statistic only; informs no choice",
        "data_provenance_start": ps.provenance_record(vm, mm),
        "data_provenance_end": ps.provenance_record(vm2, mm2),
        "generator_sha256": {f: ps.sha256_file(REPO_ROOT / f) for f in sorted(set(GENERATOR.values()))},
        "target_error_modules_sha256": te.sha256_map(),
        "driver_sha256": {MODULE: ps.sha256_file(REPO_ROOT / MODULE)},
        "loaded_srcontrol_modules_sha256": hashes,
        "bytes_levels_total": level_bytes,
        "bytes_axes_root": ps.dir_bytes(AXES_ROOT),
        "pysr_roadrunner_absent_in_driver": True,
        "wall_s": round(time.time() - t_start, 2),
        "levels": ordered,
    }
    ps.write_json(GENERATION, doc)
    print(f"wrote {ps.rel(GENERATION)}: {len(ordered)} levels {doc['levels_per_axis']}; level bytes "
          f"{level_bytes}; wall {doc['wall_s']} s", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_axes_gen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--axis", nargs="+", choices=AXES, default=list(AXES))
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_axes_gen"]
                       + list(sys.argv[1:] if argv is None else argv))
    axes = [a for a in AXES if a in args.axis]
    rc = run(axes, command)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
