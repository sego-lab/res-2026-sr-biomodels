"""perturb-e stage (a) on the retained rows t_2..t_100.

    .venv/bin/python -m srcontrol.perturb_e_pilot_r1 run
        # refuses if pilot-r1.json, pilot-r1.md or any fd<p>-t2 directory (p in 2, 4, 6, 8)
        # already exists

Wrapper around srcontrol/perturb_e_pilot.py and srcontrol/perturb_e_control.py, both imported
unchanged. It repeats the pilot of srcontrol/perturb_e_pilot.py with one difference: every target,
residual and statistic is taken over rows t_2, ..., t_100 (101-point grid indices 2..100,
full-grid indices 32, 48, ..., 1600; 99 times per replicate, 3960 rows per equation). The stencils
still use all 101 times t_0, ..., t_100:
y_p = perturb_e_pilot.fd_target(fd_operator_u(p), t_101, X_101)[:, 1:, :] (fd_target keeps rows
t_1..t_100; the slice drops t_1).

1. Data provenance (manifests). Script sha256 and operator code sha256 taken before any target is
   computed. Operator check re-run by perturb_e_pilot.operator_check on
   perturb_e_pilot.fd_operator_u (operators unchanged).
2. Targets on rows t_2..t_100 for p in {2, 4, 6, 8}; reference ref1601 = perturb_c_level.central_h1
   on all 1601 source times (central_operator(1601)) at full-grid indices 32, 48, ..., 1600,
   reported only. Inputs checked: t and X equal fd2's stored t and X with their first row removed;
   y_2 equals fd2's stored dXdt with its first row removed. e and residual structure per
   variant: a temporary sample directory under $TMPDIR (fd2's layout, fd2's meta.json files
   copied) evaluated by srcontrol.perturb_d_target_error.process_new_config (imported unchanged;
   SCREEN_ROOT rebound in this process only), removed after use. Statistics:
   perturb_e_pilot.block_stats with the two even-spread counts read against 1/99. k1 check: e per
   pair and p equal to runs/perturb-e/control/diagnostics/drop_leading.json k1 within 1e-12
   relative.
3. Carry rule: perturb_e_pilot.carry, unchanged.
4. pilot-r1.json and pilot-r1.md written (first write; sha256 recorded) before any directory of
   step 5.
5. For p = 2 and each carried p: runs/perturb-e/control/fd<p>-t2/ in fd2's format with t, X, dXdt
   sliced to rows t_2..t_100; arrays checked equal to the existing fd<p>/ arrays with their first
   row removed where fd<p>/ exists; target_error.json, data-bm/target_error.json and
   target_error_structure.json by process_new_config, per-pair e checked equal to pilot-r1.json;
   equation selection of srcontrol.perturb_c_fit / perturb_c_bm_fit checked (37 per seed).
   pilot-r1.json and pilot-r1.md are then updated with a candidate_directories block.

Data provenance: data/verify_manifest.py exit 0 and manifest_hash, and the runs/perturb-c/models/
manifest hash, before and after, in every output. Random seeds: root seeds and kept draw indices
copied from fd2 into every directory and checked against the source npz. Script sha256: this
module, srcontrol/perturb_e_pilot.py, srcontrol/perturb_e_control.py and every srcontrol module
loaded, in every output; the operator code (sha256 of each function's source text) in
pilot-r1.json. Only the threshold calibration, the reported e and structure and the carry rule read
deposited_rhs. This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_e_control as pc            # imported unchanged
import srcontrol.perturb_e_pilot as pp              # imported unchanged
from srcontrol.score import _clean

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

te = pp.te                                           # srcontrol.perturb_d_target_error, unchanged
ps, lv, li = pc.ps, pc.lv, pc.li

MODULE = "srcontrol/perturb_e_pilot_r1.py"
REPO_ROOT = pc.REPO_ROOT
CONTROL = pc.CONTROL
FD2 = pp.FD2
PILOT_JSON = pp.PILOT_JSON                           # superseded t_1..t_100 record (read only)
PILOT_MD = pp.PILOT_MD
PILOT_R1_JSON = CONTROL / "pilot-r1.json"
PILOT_R1_MD = CONTROL / "pilot-r1.md"
DROP_LEADING = CONTROL / "diagnostics" / "drop_leading.json"
DROP_LEADING_PY = CONTROL / "diagnostics" / "drop_leading.py"
READ_ONLY_DIRS = (CONTROL / "fd2", CONTROL / "fd6", CONTROL / "fd8")
ROOT_SEEDS = pp.ROOT_SEEDS
ORDERS = pp.ORDERS
M = pp.M                                             # 101
IDX = pc.IDX                                         # 0, 16, ..., 1600
FIRST = 2                                            # first retained grid index (t_2)
RETAINED_R1 = IDX[FIRST:]                            # 32, 48, ..., 1600
T_PER = M - FIRST                                    # 99
ROWS_PER_EQ = pc.N * T_PER                           # 3960
EVEN_R1 = 1.0 / T_PER
K1_TOL = 1e-12
N_PAIRS = pp.N_PAIRS
N_CLASS = pp.N_CLASS
REF = pp.REF
VARIANTS = pp.VARIANTS
ROW_SET_NAME = "full_no_t0_t1"
ROW_SET_RULE = ("rows 2, ..., 100 of the 101-point full-window grid (t_0 and t_1 dropped); the "
                "stencils use all 101 times t_0, ..., t_100 and only rows t_2, ..., t_100 enter "
                "the regression and the statistics")

if (RETAINED_R1.size != 99 or int(RETAINED_R1[0]) != 32 or int(RETAINED_R1[-1]) != 1600
        or ROWS_PER_EQ != 3960):
    raise SystemExit("row-set constants differ from the design")

TE_METHOD = ("temporary sample directory per variant under $TMPDIR (fd2's layout: fd2's meta.json "
             "files copied, npz with t and X on rows t_2..t_100 and the variant's dXdt on the same "
             "rows, level.json from fd2's with absolute sample paths and the t_2..t_100 row set), "
             "evaluated by srcontrol.perturb_d_target_error.process_new_config imported unchanged "
             "with its SCREEN_ROOT rebound to the temporary root in this process only; removed after "
             "its target_error_structure.json is read (the method of srcontrol.perturb_e_pilot)")
STATS_METHOD = ("srcontrol.perturb_e_pilot.block_stats (imported unchanged) per class; its "
                "count_share_first_gt_even and count_share_last_gt_even are recomputed against "
                "1/99 (the even spread over the 99 retained times)")
K1_RULE = ("for each p in {2, 4, 6, 8} and each of the 111 pairs, |e - k1| <= 1e-12 |k1|, e from "
           "process_new_config on rows t_2..t_100 and k1 the value of "
           "runs/perturb-e/control/diagnostics/drop_leading.json for the same (seed, model, "
           "variable, p); pass at 111 of 111 pairs per p")


def name_of(p: int) -> str:
    return f"fd{p}-t2"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_epoch(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------------------------
# Script sha256
# ---------------------------------------------------------------------------------------------


def loaded_module_hashes() -> dict:
    """sha256 of this module (runs as __main__ under python -m) and of every srcontrol module
    loaded in this process."""
    out = {MODULE: ps.sha256_file(REPO_ROOT / MODULE)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.startswith("srcontrol") and f:
            out[ps.rel(Path(f))] = ps.sha256_file(Path(f))
    return out


def tree_sha256(paths: Sequence[Path]) -> dict:
    out = {}
    for p in paths:
        if p.is_file():
            out[ps.rel(p)] = ps.sha256_file(p)
            continue
        for root, _, files in os.walk(p):
            for f in sorted(files):
                q = Path(root) / f
                out[ps.rel(q)] = ps.sha256_file(q)
    return out


# ---------------------------------------------------------------------------------------------
# Statistics (perturb_e_pilot.block_stats, even spread 1/99)
# ---------------------------------------------------------------------------------------------


def block_stats(rows: list[dict]) -> dict:
    s = pp.block_stats(rows)
    sf = [r["share_first"] for r in rows if r["share_first"] is not None]
    sl = [r["share_last"] for r in rows if r["share_last"] is not None]
    s["count_share_first_gt_even"] = int(sum(1 for v in sf if v > EVEN_R1))
    s["count_share_last_gt_even"] = int(sum(1 for v in sl if v > EVEN_R1))
    return s


def variant_stats(rows: list[dict]) -> dict:
    return {"overall": block_stats(rows),
            "mass_action": block_stats([r for r in rows if r["kinetic_class"] == "mass_action"]),
            "saturating": block_stats([r for r in rows if r["kinetic_class"] == "saturating"]),
            "even_spread_reference": EVEN_R1,
            "even_spread_reference_rule": ("1 / (number of retained times) = 1/99 on rows "
                                           "t_2..t_100"),
            "quantile_method": "medians numpy.median; quartiles numpy.percentile, linear "
                               "interpolation"}


# ---------------------------------------------------------------------------------------------
# Step 2: targets on rows t_2..t_100
# ---------------------------------------------------------------------------------------------


def build_targets(specs: list[dict], ops: dict) -> dict:
    base, tg = {}, {v: {} for v in VARIANTS}
    in_checks, p2_checks, src_checks = [], [], {}
    for seed in ROOT_SEEDS:
        src = pc.load_source(seed)
        src_checks[f"s{seed}"] = pc.check_recorded_hashes(src["meta"]["sha256"],
                                                           f"{src['path']}/meta.json")
        for spec in specs:
            mid, grp = spec["model_id"], ps.group(spec)
            a = src["arrays"][mid]
            t_full, x_full = a["t"], a["X"]
            if x_full.shape[0] != pc.N or len(a["kept"]) != pc.N:
                raise SystemExit(f"s{seed} {mid}: source has {x_full.shape[0]} replicates")
            t101, x101 = t_full[IDX], x_full[:, IDX, :]
            t_r, x_r = t101[FIRST:], x101[:, FIRST:, :]
            with np.load(FD2 / grp / f"s{seed}" / f"{mid}.npz") as z:
                t_s, x_s, d_s = np.asarray(z["t"]), np.asarray(z["X"]), np.asarray(z["dXdt"])
                sp_s = [str(s) for s in z["species"]]
            kept_meta = json.loads((FD2 / grp / f"s{seed}" / "meta.json").read_text()
                                   )["models"][mid]["kept_draw_indices"]
            chk = {"seed": seed, "model_id": mid,
                   "t_equal_fd2_first_row_removed": bool(np.array_equal(t_r, t_s[1:])),
                   "X_equal_fd2_first_row_removed": bool(np.array_equal(x_r, x_s[:, 1:, :])),
                   "t_equal_source_full_grid_32_to_1600": bool(np.array_equal(
                       t_r, t_full[RETAINED_R1])),
                   "species_equal_fd2": sp_s == a["species"],
                   "kept_draw_indices_equal_fd2_meta": list(kept_meta) == list(a["kept"])}
            in_checks.append(chk)
            if not all(v for k, v in chk.items() if k not in ("seed", "model_id")):
                raise SystemExit(f"s{seed} {mid}: input check failed {chk}")
            base[(seed, mid)] = {"t": t_r, "X": x_r, "species": a["species"], "group": grp,
                                 "kept": list(a["kept"])}
            for p in ORDERS:
                tg[f"fd{p}"][(seed, mid)] = pp.fd_target(ops[p][0], t101, x101)[:, FIRST - 1:, :]
            c2 = pc.series_check(tg["fd2"][(seed, mid)], d_s[:, 1:, :])
            p2_checks.append({"seed": seed, "model_id": mid, "array_equal": c2["array_equal"],
                              "pass_1e-12_series_max": c2["pass"],
                              "max_rel_diff_series": c2.get("max_rel_diff_series")})
            tg[REF][(seed, mid)] = lv.central_h1(t_full, x_full)[:, RETAINED_R1, :]
            for v in VARIANTS:
                y = tg[v][(seed, mid)]
                if y.shape != (pc.N, T_PER, len(a["species"])) or not np.all(np.isfinite(y)):
                    raise SystemExit(f"s{seed} {mid} {v}: target shape {y.shape} or non-finite")
        del src
    n_eq = sum(1 for c in p2_checks if c["array_equal"])
    n_tol = sum(1 for c in p2_checks if c["pass_1e-12_series_max"])
    if n_tol != len(p2_checks):
        raise SystemExit(f"y_2 differs from fd2's stored dXdt[:, 1:] beyond 1e-12 at "
                         f"{len(p2_checks) - n_tol} (seed, model) pairs")
    return {"base": base, "targets": tg, "source_sha256_check": src_checks,
            "input_check": {"rule": ("t_101[2:] and X_101[:, 2:] against fd2's stored t[1:] and "
                                     "X[:, 1:] (numpy.array_equal); t against the source "
                                     "t[32::16]; species and kept_draw_indices against fd2"),
                            "pairs": len(in_checks),
                            "all_pass": all(all(v for k, v in c.items()
                                                if k not in ("seed", "model_id"))
                                            for c in in_checks),
                            "per_seed_model": in_checks},
            "p2_vs_fd2_first_row_removed": {
                "rule": ("y_2 on rows t_2..t_100 against fd2's stored dXdt[:, 1:] "
                         "(numpy.array_equal; per (replicate, species) series max|a - b| <= "
                         "1e-12 max|b|)"),
                "pairs": len(p2_checks), "array_equal": n_eq, "pass_1e-12": n_tol,
                "max_rel_diff_series": max(c["max_rel_diff_series"] or 0.0 for c in p2_checks),
                "per_seed_model": p2_checks}}


# ---------------------------------------------------------------------------------------------
# Target error through process_new_config (temporary sample directories)
# ---------------------------------------------------------------------------------------------


def row_set_level() -> dict:
    return {"name": ROW_SET_NAME, "rule": ROW_SET_RULE}


def ref_estimator() -> dict:
    return {"id": REF, "family": "finite_difference", "order": 2,
            "rule": "srcontrol.perturb_c_level.central_h1 on all 1601 source times "
                    "(central_operator(1601), h = stop/1600), rows at full-grid indices 32, 48, "
                    "..., 1600; reported only, never a target"}


def temp_level(fd2_level: dict, variant: str, cdir: Path) -> dict:
    lvl = copy.deepcopy(fd2_level)
    lvl["level_name"] = variant
    lvl["config_id"] = variant
    lvl["estimator"] = pp.estimator_record(int(variant[2:])) if variant != REF else ref_estimator()
    lvl["row_set"] = row_set_level()
    lvl["full_grid_indices"] = [int(i) for i in RETAINED_R1]
    lvl["times_per_replicate"] = T_PER
    lvl["rows_per_equation"] = ROWS_PER_EQ
    for key, grp in (("samples", "data"), ("samples_bm", "data-bm")):
        for sk, s in lvl[key].items():
            s["path"] = str(cdir / grp / sk)
    return lvl


def run_temp_variant(tmp_root: Path, variant: str, fd2_level: dict, base: dict, targets: dict,
                     classes: dict, vm: dict, mm: dict, hashes: dict, command: str) -> dict:
    cdir = tmp_root / variant
    pp.write_sample_dirs(cdir, variant, base, targets, compress=False)
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            shutil.copyfile(FD2 / grp / f"s{seed}" / "meta.json",
                            cdir / grp / f"s{seed}" / "meta.json")
    ps.write_json(cdir / "level.json", temp_level(fd2_level, variant, cdir))
    te.SCREEN_ROOT = tmp_root
    t0 = time.time()
    te.process_new_config(variant, vm, mm, hashes, f"{command} (pilot-r1 variant {variant})")
    rows_ok = rows_check(cdir)
    rows, pooled = pp.read_pairs(cdir, classes)
    shutil.rmtree(cdir)
    return {"rows": rows, "te_pooled": pooled, "rows_check": rows_ok,
            "wall_s": round(time.time() - t0, 2)}


def rows_check(cdir: Path) -> dict:
    """Every row of target_error.json and data-bm/target_error.json has rows = 3960."""
    n, bad = 0, []
    for f in (cdir / "target_error.json", cdir / "data-bm" / "target_error.json"):
        d = json.loads(f.read_text())
        for sk, s in d["samples"].items():
            for r in s["equations"]:
                n += 1
                if int(r["rows"]) != ROWS_PER_EQ:
                    bad.append(f"{sk} {r['model_id']}:{r['variable']} rows {r['rows']}")
    if n != N_PAIRS or bad:
        raise SystemExit(f"{cdir}: {n} rows, rows per equation differ from {ROWS_PER_EQ}: {bad}")
    return {"pairs": n, "rows_per_equation": ROWS_PER_EQ, "all_equal": True}


def k1_comparison(variants: dict) -> dict:
    dl = json.loads(DROP_LEADING.read_text())
    by = {(int(r["seed"]), r["model"], r["var"], int(r["p"])): float(r["k1"]) for r in dl["rows"]}
    per_p, ok_all = {}, True
    for p in ORDERS:
        rows = variants[f"fd{p}"]["rows"]
        n_ok = n_eq = 0
        worst = 0.0
        fails = []
        for key, r in sorted(rows.items()):
            b = by[(key[0], key[1], key[2], p)]
            a = r["e"]
            rd = abs(a - b) / abs(b) if b != 0 else (0.0 if a == b else float("inf"))
            worst = max(worst, rd)
            n_eq += int(a == b)
            if rd <= K1_TOL:
                n_ok += 1
            else:
                fails.append({"seed": key[0], "model_id": key[1], "variable": key[2], "e": a,
                              "k1": b, "rel_diff": rd})
        ok = n_ok == N_PAIRS and len(rows) == N_PAIRS
        ok_all = ok_all and ok
        per_p[f"p{p}"] = {"pairs": len(rows), "within_1e-12": n_ok, "bitwise_equal": n_eq,
                          "max_rel_diff": worst, "pass": ok, "failures": fails}
    return {"rule": K1_RULE, "file": ps.rel(DROP_LEADING),
            "file_sha256": ps.sha256_file(DROP_LEADING),
            "script_sha256_recorded_in_file": dl.get("script_sha256"),
            "script_file_sha256": ps.sha256_file(DROP_LEADING_PY),
            "rows_in_file": len(dl["rows"]), "per_p": per_p, "pass": ok_all}


# ---------------------------------------------------------------------------------------------
# Step 5: candidate directories fd<p>-t2 in fd2's format
# ---------------------------------------------------------------------------------------------


def postprocess_te(cdir: Path, mm: dict) -> None:
    for p in (cdir / "target_error.json", cdir / "data-bm" / "target_error.json",
              cdir / "target_error_structure.json"):
        d = json.loads(p.read_text())
        d["models_manifest_hash"] = mm["manifest_hash"]
        d["row_set"] = {**row_set_level(), "times_per_replicate": T_PER,
                        "rows_per_equation": ROWS_PER_EQ}
        if p.name == "target_error_structure.json":
            d["even_spread_reference_retained_rows"] = {
                "value": EVEN_R1,
                "rule": "1 / (number of retained times) = 1/99 on rows t_2..t_100",
                "note": ("pooled.even_spread_reference is process_new_config's 1/(M - 1) with "
                         "level.json M = 101 (the grid size), left as computed; the reading "
                         "against 1/99 is in runs/perturb-e/control/pilot-r1.json")}
        ps.write_json(p, d)


def write_candidate(p: int, base: dict, y: dict, vm: dict, mm: dict, hashes: dict,
                    command: str, fd2_level: dict) -> dict:
    t_start = time.time()
    name = name_of(p)
    cdir = CONTROL / name
    if cdir.exists():
        raise SystemExit(f"{ps.rel(cdir)} exists; not overwritten")
    old = CONTROL / f"fd{p}"
    old = old if (old / "level.json").is_file() else None
    est = pp.estimator_record(p)
    call = (f"srcontrol.perturb_e_pilot.fd_target(fd_operator_u({p}), t_101, X_101)[:, 1:, :] "
            "(operator on all 101 times; rows t_2..t_100 kept)")
    samples = {"data": {}, "data-bm": {}}
    prev = []
    for seed in ROOT_SEEDS:
        for grp in ("data", "data-bm"):
            out = cdir / grp / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            meta = json.loads((FD2 / grp / f"s{seed}" / "meta.json").read_text())
            models = {}
            for mid in meta["model_ids"]:
                b = base[(seed, mid)]
                np.savez(out / f"{mid}.npz", t=b["t"], X=b["X"], dXdt=y[(seed, mid)],
                         species=np.array(b["species"], dtype=np.str_))
                with np.load(out / f"{mid}.npz") as z:
                    tw, xw, dw = np.array(z["t"]), np.array(z["X"]), np.array(z["dXdt"])
                    spw = [str(s) for s in z["species"]]
                with np.load(pc.source_dir(seed) / f"{mid}.npz") as zs:
                    t_src = np.asarray(zs["t"])[RETAINED_R1]
                    kept_src = [int(k) for k in zs["kept_draw_indices"]]
                check = {"shape": list(xw.shape),
                         "rows_per_equation": int(xw.shape[0] * xw.shape[1]),
                         "t_identical": bool(np.array_equal(tw, b["t"])),
                         "X_identical": bool(np.array_equal(xw, b["X"])),
                         "dXdt_identical": bool(np.array_equal(dw, y[(seed, mid)])),
                         "t_equals_source_retained": bool(np.array_equal(tw, t_src)),
                         "species_identical": spw == b["species"],
                         "dXdt_nonfinite_entries": int(np.sum(~np.isfinite(dw))),
                         "dXdt_max_abs": float(np.nanmax(np.abs(dw)))}
                if old is not None:
                    with np.load(old / grp / f"s{seed}" / f"{mid}.npz") as zo:
                        pr = {"seed": seed, "model_id": mid,
                              "t": bool(np.array_equal(tw, np.asarray(zo["t"])[1:])),
                              "X": bool(np.array_equal(xw, np.asarray(zo["X"])[:, 1:, :])),
                              "dXdt": bool(np.array_equal(dw, np.asarray(zo["dXdt"])[:, 1:, :]))}
                    prev.append(pr)
                    if not (pr["t"] and pr["X"] and pr["dXdt"]):
                        raise SystemExit(f"{ps.rel(out)}/{mid}: differs from {ps.rel(old)} with "
                                         f"its first row removed {pr}")
                r = copy.deepcopy(meta["models"][mid])
                if (list(r["kept_draw_indices"]) != b["kept"]
                        or list(r["kept_draw_indices"]) != kept_src):
                    raise SystemExit(f"{mid}: kept_draw_indices differ from the source")
                if not (all(check[k] for k in ("t_identical", "X_identical", "dXdt_identical",
                                               "t_equals_source_retained", "species_identical"))
                        and check["dXdt_nonfinite_entries"] == 0
                        and check["shape"] == [pc.N, T_PER, len(b["species"])]
                        and check["rows_per_equation"] == ROWS_PER_EQ):
                    raise SystemExit(f"{ps.rel(out)}/{mid}: write check failed {check}")
                r["check"] = check
                r["derivation"] = (f"integrated on numpy.linspace(0, stop, {pc.M_FULL}); times at "
                                   "full-grid indices 0, 16, ..., 1600 (101 times); order-"
                                   f"{p} finite difference (srcontrol.perturb_e_pilot.fd_target) "
                                   "on that 101-point grid (stencils on t_0..t_100); retained "
                                   "rows 2, ..., 100")
                models[mid] = r
            new = copy.deepcopy(meta)
            new.update({
                "command": command, **ps.provenance_record(vm, mm), "config_id": name,
                "M": T_PER,
                "row_set": {"name": ROW_SET_NAME,
                            "rule": ("101-point grid time indices 2, ..., 100 (t_0 and t_1 "
                                     "dropped); stencils on all 101 times"),
                            "slice": {"t": "t_101[2:]", "X": "X_101[:, 2:]",
                                      "dXdt": "dXdt_101[:, 2:]"},
                            "full_grid_indices": "32, 48, ..., 1600",
                            "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ},
                "estimator": {**est, "call": call},
                "numpy_version": np.__version__, "sha256": hashes,
                "npz_fields": {"t": f"({T_PER},)", "X": f"(R, {T_PER}, S)",
                               "dXdt": f"(R, {T_PER}, S)", "species": "(S,)"},
                "level_name": name, "value": {**meta["value"], "p": p}, "models": models})
            new["protocol"] = {**meta["protocol"],
                               "targets": f"fd{p} (order-{p} Fornberg finite difference) estimate "
                                          "from the sample's own 101 times only (stencils on "
                                          "t_0..t_100), rows t_2..t_100 retained; roadrunner "
                                          "rates not computed; the 1601-time source states are "
                                          "not used"}
            if list(new) != list(meta):
                raise SystemExit("meta.json key set differs from fd2's")
            ps.write_json(out / "meta.json", new)
            s_old = (fd2_level["samples"] if grp == "data" else fd2_level["samples_bm"])[f"s{seed}"]
            s_new = copy.deepcopy(s_old)
            s_new["path"] = ps.rel(out)
            for mid, pm in s_new["per_model"].items():
                if pm["kept_draw_indices"] != models[mid]["kept_draw_indices"]:
                    raise SystemExit(f"{mid}: kept_draw_indices differ between level and meta")
            samples[grp][f"s{seed}"] = s_new
    sel = pc.selection_check(cdir, fd2_level["equation_list"])
    if not sel["ok"]:
        raise SystemExit(f"{name}: selection check failed")
    level = copy.deepcopy(fd2_level)
    level.update({
        "level_name": name, "config_id": name,
        "value": {**fd2_level["value"], "p": p},
        "control_note": ("perturb-e has no adopted control yet; this is candidate control "
                         f"{name} on rows t_2..t_100, "
                         + ("p = 2, fitted with every carried order" if p == 2 else
                            f"carried by the stage (a) rule recorded in {ps.rel(PILOT_R1_JSON)}")),
        "full_grid_indices": [int(i) for i in RETAINED_R1],
        "full_grid_indices_rule": "retained rows at full-grid indices 32, 48, ..., 1600",
        "row_set": row_set_level(),
        "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ,
        "estimator": est, "samples": samples["data"], "samples_bm": samples["data-bm"],
        "selection_check": sel,
        "source": {f"s{seed}": {"path": ps.rel(pc.source_dir(seed)),
                                "meta_sha256": ps.sha256_file(pc.source_dir(seed) / "meta.json"),
                                "sha256_check": pc.check_recorded_hashes(
                                    json.loads((pc.source_dir(seed) / "meta.json").read_text()
                                               )["sha256"],
                                    f"{ps.rel(pc.source_dir(seed))}/meta.json")}
                   for seed in ROOT_SEEDS},
        **ps.provenance_record(vm, mm), "sha256": hashes,
        "command": command, "wall_s": round(time.time() - t_start, 2)})
    if list(level) != list(fd2_level):
        raise SystemExit("level.json key set differs from fd2's")
    ps.write_json(cdir / "level.json", level)
    return {"dir": ps.rel(cdir), "p": p, "level_json_written_at_utc": now_utc(),
            "selection_check_ok": sel["ok"],
            "selection_equations_per_seed": {k: v["perturb_c_fit"]["equations"]
                                             + v["perturb_c_bm_fit"]["equations"]
                                             for k, v in sel["per_seed"].items()},
            "previous_directory_check": (
                {"reference": ps.rel(old),
                 "rule": ("numpy.array_equal of t, X, dXdt against the reference's t[1:], "
                          "X[:, 1:], dXdt[:, 1:]"),
                 "pairs": len(prev),
                 "t_equal": sum(c["t"] for c in prev), "X_equal": sum(c["X"] for c in prev),
                 "dXdt_equal": sum(c["dXdt"] for c in prev),
                 "all_equal": all(c["t"] and c["X"] and c["dXdt"] for c in prev)}
                if old is not None else {"reference": None,
                                         "note": f"no runs/perturb-e/control/fd{p}/ exists"}),
            "wall_s": level["wall_s"]}


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------


def fmt(x, spec=".3e") -> str:
    return "n/a" if x is None else format(x, spec)


def markdown(doc: dict) -> str:
    L = ["# Stage (a) pilot on rows t_2..t_100: finite-difference orders 2, 4, 6, 8", "",
         f"Command: `{doc['command']}`. Written {doc['written_at_utc']} (first write); wall time "
         f"{doc['wall_s']} s. Data provenance: manifest_hash {doc['manifest_hash']}, models "
         f"manifest {doc['models_manifest_hash']}.", "",
         f"Row set: {ROW_SET_RULE}. 99 times per "
         "replicate, 3960 rows per equation. This record supersedes "
         f"`{doc['supersedes']['file']}` (rows t_1..t_100, 4000 rows per equation; kept "
         "unchanged).", "",
         "Grid: 101 times t_k = k stop/100 (source indices 0, 16, ..., 1600), N = 40 replicates "
         "per model, 111 (sample, equation) pairs: 69 mass_action, 42 saturating. ref1601 is the "
         "second-order central difference on all 1601 source times, rows at indices 32, 48, ..., "
         "1600 (reported only, never a target).", "",
         f"Target error method: {doc['target_error_method']}.", "",
         "## Target error and structure", "",
         "| variant | median e all | median e mass_action | median e saturating | q25 / q75 e all "
         "| e <= 0.05 (all / ma / sat) | lag-1 < 0 (all / ma / sat) | median first-time share "
         "| median last-time share | first-time share > 1/99 (all) | even 1/99 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        o, ma, sa = s["overall"], s["mass_action"], s["saturating"]
        L.append(f"| {v} | {fmt(o['median_e'])} | {fmt(ma['median_e'])} | {fmt(sa['median_e'])} "
                 f"| {fmt(o['q25_e'])} / {fmt(o['q75_e'])} "
                 f"| {o['count_e_le_0.05']} / {ma['count_e_le_0.05']} / {sa['count_e_le_0.05']} "
                 f"| {o['count_lag1_neg']} / {ma['count_lag1_neg']} / {sa['count_lag1_neg']} "
                 f"| {fmt(o['median_share_first'])} | {fmt(o['median_share_last'])} "
                 f"| {o['count_share_first_gt_even']} | {fmt(EVEN_R1)} |")
    L += ["", "Per class quartiles of e (q25 / median / q75):", "",
          "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['q25_e'])} / {fmt(s[c]['median_e'])} / {fmt(s[c]['q75_e'])}"
            for c in ("mass_action", "saturating")) + " |")
    L += ["", "Median first- (t_2) and last-retained-time (t_100) share by class (first / last):",
          "", "| variant | mass_action | saturating |", "|---|---|---|"]
    for v in VARIANTS:
        s = doc["variants"][v]["stats"]
        L.append("| " + v + " | " + " | ".join(
            f"{fmt(s[c]['median_share_first'])} / {fmt(s[c]['median_share_last'])}"
            for c in ("mass_action", "saturating")) + " |")
    k = doc["k1_comparison"]
    L += ["", f"## k1 comparison (pass = {str(k['pass']).lower()})", "", k["rule"] + ".", "",
          "| p | pairs | within 1e-12 | bitwise equal | max relative difference |",
          "|---|---|---|---|---|"]
    for p in ORDERS:
        r = k["per_p"][f"p{p}"]
        L.append(f"| {p} | {r['pairs']} | {r['within_1e-12']} | {r['bitwise_equal']} | "
                 f"{fmt(r['max_rel_diff'])} |")
    w = doc["operator_check"]
    L += ["", f"## Operator check, re-run (failed = {str(w['failed']).lower()})", "",
          "| p | (i) max deviation / bound scale over 10 models, k = 0..p | (i) pass | (ii) stencil "
          "indices in 0..100 | (iii) D_2 vs central_operator(101) |", "|---|---|---|---|---|"]
    for p in ORDERS:
        r = w["per_p"][f"p{p}"]
        iii = r.get("check_iii_d2_vs_central_operator")
        iii_s = (f"pass {str(iii['pass']).lower()}, max row rel diff {fmt(iii['max_row_rel_diff'])}, "
                 f"array_equal {str(iii['array_equal_u_units']).lower()}" if iii else "n/a")
        L.append(f"| {p} | {fmt(r['check_i_polynomial_exactness']['max_dev_over_scale'])} | "
                 f"{str(r['check_i_polynomial_exactness']['pass']).lower()} | "
                 f"{str(r['check_ii_stencil_indices']['pass']).lower()} (indices "
                 f"{r['check_ii_stencil_indices']['min_index']}..."
                 f"{r['check_ii_stencil_indices']['max_index']}) | {iii_s} |")
    L.append("")
    L.append(f"Operator check record equal to the one in `{doc['supersedes']['file']}`: "
             f"{str(doc['operator_check_equal_to_pilot_json']).lower()}.")
    t = doc["targets"]
    L += ["", f"Inputs: t, X on rows t_2..t_100 equal fd2's stored t, X with the first row "
              f"removed at {sum(1 for c in t['input_check']['per_seed_model'] if c['t_equal_fd2_first_row_removed'] and c['X_equal_fd2_first_row_removed'])} "
              f"of {t['input_check']['pairs']} (seed, model). y_2 against fd2's stored dXdt with "
              f"the first row removed: array_equal at {t['p2_vs_fd2_first_row_removed']['array_equal']} "
              f"of {t['p2_vs_fd2_first_row_removed']['pairs']} (max relative series deviation "
              f"{fmt(t['p2_vs_fd2_first_row_removed']['max_rel_diff_series'])}).", "",
          "## Carry rule", "", doc["carry_rule"]["rule"], "",
          "| p | median e saturating | minus p = 2 | ratio to p = 2 | median e all | eligible |",
          "|---|---|---|---|---|---|"]
    c = doc["carry_rule"]
    for p in ORDERS:
        v = c["values"][f"p{p}"]
        L.append(f"| {p} | {fmt(v['median_e_saturating'])} | "
                 f"{fmt(v['median_e_saturating_minus_p2'], '+.3e')} | "
                 f"{fmt(v['median_e_saturating_ratio_to_p2'], '.4f')} | {fmt(v['median_e_all'])} | "
                 f"{'reference' if p == 2 else str(p in c['eligible']).lower()} |")
    L += ["", f"Eligible: {c['eligible']}; ranked: {c['ranked']}; carried: {c['carried']}; "
              f"tie-break used: {str(c['tie_break_used']).lower()}."]
    if "rank_cut" in c["margins"]:
        rc = c["margins"]["rank_cut"]
        L.append(f"Rank cut: p = {rc['first_not_carried']} median saturating e exceeds p = "
                 f"{rc['last_carried']} by {fmt(rc['median_e_saturating_difference'])}.")
    cd = doc.get("candidate_directories")
    if cd:
        L += ["", "## Candidate directories on rows t_2..t_100", "",
              f"Written after this file's first write ({cd['pilot_r1_json_first_write']['written_at_utc']}, "
              f"sha256 {cd['pilot_r1_json_first_write']['sha256']}).", ""]
        for nm, r in cd["directories"].items():
            pc_ = r["previous_directory_check"]
            prev_s = (f"t, X, dXdt equal `{pc_['reference']}` with the first row removed at "
                      f"{pc_['dXdt_equal']} of {pc_['pairs']} (seed, model)"
                      if pc_.get("reference") else pc_.get("note", ""))
            L.append(f"- `{r['dir']}`: level.json written {r['level_json_written_at_utc']}, created "
                     f"after pilot-r1.json first write {str(r['created_after_pilot_r1_json_first_write']).lower()}; "
                     f"selection {r['selection_equations_per_seed']} equations per seed (ok "
                     f"{str(r['selection_check_ok']).lower()}); per-pair e equal to this record at "
                     f"{r['e_vs_pilot_r1']['e_equal']} of {r['e_vs_pilot_r1']['pairs']}; {prev_s}; "
                     f"{r['bytes']} bytes.")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def run(command: str) -> int:
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    t_start = time.time()
    for f in [PILOT_R1_JSON, PILOT_R1_MD] + [CONTROL / name_of(p) for p in ORDERS]:
        if f.exists():
            raise SystemExit(f"{ps.rel(f)} exists; not overwritten")
    ro_before = tree_sha256(list(READ_ONLY_DIRS) + [PILOT_JSON, PILOT_MD])
    vm, mm = ps.manifests()
    print(f"verify_manifest exit {vm['exit_code']} manifest_hash {vm['manifest_hash']}; models "
          f"manifest {mm['manifest_hash']}", flush=True)
    hashes = loaded_module_hashes()
    specs = li.model_specs()
    if [s["model_id"] for s in specs] != pc.DATA_MODELS + pc.BM_MODELS:
        raise SystemExit("model order differs from perturb_c_level MODELS_DATA + MODELS_BM")
    classes = pp.kinetic_classes(specs)
    fd2_level = json.loads((FD2 / "level.json").read_text())
    fd2_level_sha = ps.sha256_file(FD2 / "level.json")
    pilot_old = json.loads(PILOT_JSON.read_text())

    # Step 1: operators and operator check (perturb_e_pilot.operator_check, unchanged)
    ops = {p: pp.fd_operator_u(p) for p in ORDERS}
    grids = {}
    for spec in specs:
        mid = spec["model_id"]
        ts = []
        for seed in ROOT_SEEDS:
            with np.load(pc.source_dir(seed) / f"{mid}.npz") as z:
                ts.append(np.asarray(z["t"]))
        stop = float(spec["record"]["stop"])
        if not all(np.array_equal(t, ts[0]) for t in ts) or ts[0][-1] != stop \
                or not np.array_equal(ts[0], np.linspace(0.0, stop, pc.M_FULL)):
            raise SystemExit(f"{mid}: source t differs across seeds or from linspace(0, stop, 1601)")
        grids[mid] = (ts[0][IDX], stop)
    opdoc = pp.operator_check(ops, grids)
    op_same = json.loads(json.dumps(_clean(opdoc))) == pilot_old["operator_check"]
    print(f"operator check failed {opdoc['failed']}; equal to pilot.json operator_check "
          f"{op_same}", flush=True)
    base_doc = {"command": command, "module": MODULE,
                **ps.provenance_record(vm, mm),
                "script_sha256": hashes, "operator_code_sha256": pp.operator_code_hashes(),
                "row_set": {**row_set_level(), "grid_indices": "2, 3, ..., 100",
                            "full_grid_indices": [int(i) for i in RETAINED_R1],
                            "times_per_replicate": T_PER, "rows_per_equation": ROWS_PER_EQ,
                            "stencils": "all 101 times t_0, ..., t_100 (operators unchanged)"},
                "supersedes": {"file": ps.rel(PILOT_JSON), "file_sha256": ps.sha256_file(PILOT_JSON),
                               "row_set": "t_1..t_100 (4000 rows per equation)",
                               "status": "superseded by this record; kept unchanged",
                               "md": ps.rel(PILOT_MD)},
                "inputs": {"source": {f"s{s}": ps.rel(pc.source_dir(s)) for s in ROOT_SEEDS},
                           "fd2": ps.rel(FD2), "fd2_level_sha256": fd2_level_sha,
                           "drop_leading": ps.rel(DROP_LEADING)},
                "operator_check": opdoc, "operator_check_equal_to_pilot_json": op_same}
    iii = opdoc["per_p"]["p2"]["check_iii_d2_vs_central_operator"]
    if opdoc["failed"] or not iii["pass"]:
        base_doc.update({"written_at_utc": now_utc(), "wall_s": round(time.time() - t_start, 2),
                         "stopped": ("operator check failed" if opdoc["failed"] else
                                     "D_2 differs from central_operator(101)")
                                    + "; no target error computed"})
        ps.write_json(PILOT_R1_JSON, base_doc)
        print(f"stopped: {base_doc['stopped']}; wrote {ps.rel(PILOT_R1_JSON)}", flush=True)
        return 1

    # Step 2: targets, e and structure on rows t_2..t_100
    tg = build_targets(specs, ops)
    p2c = tg["p2_vs_fd2_first_row_removed"]
    print(f"targets built; inputs equal fd2 first row removed {tg['input_check']['all_pass']}; "
          f"y_2 array_equal fd2 dXdt[:, 1:] at {p2c['array_equal']} of {p2c['pairs']}", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="perturb_e_pilot_r1_", dir=os.environ.get("TMPDIR")))
    variants = {}
    try:
        for v in VARIANTS:
            res = run_temp_variant(tmp_root, v, fd2_level, tg["base"], tg["targets"][v], classes,
                                   vm, mm, hashes, command)
            stats = variant_stats(list(res["rows"].values()))
            if stats["overall"]["median_e"] != res["te_pooled"]["median_e"]:
                raise SystemExit(f"{v}: median e differs from process_new_config's pooled value")
            variants[v] = {"stats": stats, "te_pooled": res["te_pooled"], "rows": res["rows"],
                           "rows_check": res["rows_check"], "wall_s": res["wall_s"]}
            print(f"{v}: median e {stats['overall']['median_e']:.3e} (ma "
                  f"{stats['mass_action']['median_e']:.3e}, sat "
                  f"{stats['saturating']['median_e']:.3e}); e<=0.05 "
                  f"{stats['overall']['count_e_le_0.05']}; lag1<0 "
                  f"{stats['overall']['count_lag1_neg']}; share first "
                  f"{stats['overall']['median_share_first']:.3e} last "
                  f"{stats['overall']['median_share_last']:.3e}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_removed = not tmp_root.exists()
    k1 = k1_comparison(variants)
    print("k1 comparison: " + "; ".join(
        f"p{p} {k1['per_p'][f'p{p}']['within_1e-12']}/{k1['per_p'][f'p{p}']['pairs']} "
        f"(max rel {k1['per_p'][f'p{p}']['max_rel_diff']:.2e})" for p in ORDERS), flush=True)
    if not k1["pass"]:
        raise SystemExit("k1 comparison failed; pilot-r1.json not written")

    # Step 3: carry rule (perturb_e_pilot.carry, unchanged)
    car = pp.carry({v: variants[v]["stats"] for v in VARIANTS})
    print(f"carry: eligible {car['eligible']} ranked {car['ranked']} carried {car['carried']}",
          flush=True)

    # Step 4: pilot-r1.json and pilot-r1.md
    def pair_list(rows: dict) -> list:
        return [rows[k] for k in sorted(rows)]

    doc = dict(base_doc)
    doc.update({
        "design": {"grid": "101 times t_k = k stop/100 at source full-grid indices 0, 16, ..., 1600",
                   "orders": list(ORDERS),
                   "stencil_rules": {f"p{p}": pp.stencil_rule(p) for p in ORDERS},
                   "operator": ("D_p = fd_operator_u(p) / stop: Fornberg weights at k - a on the "
                                "nodes 0..p (units of h), divided by du = 1/100 "
                                "(srcontrol.perturb_e_pilot, unchanged)"),
                   "target": ("y_p = (fd_operator_u(p) @ block(X_101)) / stop on all 101 times, "
                              "rows t_2..t_100 kept (perturb_e_pilot.fd_target(...)[:, 1:, :]); "
                              "X_101 = source X[:, 0::16, :] of the 40 kept replicates"),
                   "reference": ("ref1601: srcontrol.perturb_c_level.central_h1(t_1601, X_1601) "
                                 "(srcontrol.estimate.central_operator(1601), h = stop/1600) at "
                                 "full-grid indices 32, 48, ..., 1600; reported only, never a "
                                 "target"),
                   "rows_per_equation": ROWS_PER_EQ, "times_per_replicate": T_PER, "N": pc.N,
                   "root_seeds": list(ROOT_SEEDS)},
        "targets": {"input_check": tg["input_check"],
                    "p2_vs_fd2_first_row_removed": tg["p2_vs_fd2_first_row_removed"],
                    "source_sha256_check": tg["source_sha256_check"]},
        "target_error_method": TE_METHOD,
        "target_error_method_temp_removed": tmp_removed,
        "target_error_functions": ("srcontrol.perturb_d_target_error.process_new_config -> "
                                   "srcontrol.perturb_c_target_error.compute_level "
                                   "(srcontrol.perturb_target_error.sample_errors / "
                                   "equation_error), add_data_structure "
                                   "(srcontrol.estimate.residual_statistics / deposited_column), "
                                   "srcontrol.perturb_c_bm_control.target_error (level_dir and "
                                   "axis overridden by process_new_config); all imported "
                                   "unchanged"),
        "statistics_method": STATS_METHOD,
        "kinetic_class": {"rule": pp.CLASS_RULE, "counts": N_CLASS, "all_rows_match_rule": True},
        "per_pair_fields": {"e": "||y - f_dep(X)|| / ||y|| over the pair's 3960 rows "
                                 "(t_2..t_100)",
                            "share_first": "share of squared residual at the first retained "
                                           "time (t_2; ref1601: full-grid index 32)",
                            "share_last": "share at the last retained time (t_100)",
                            "lag1": "lag-1 autocorrelation of the residual within a replicate "
                                    "(srcontrol.estimate.residual_statistics)"},
        "variants": {v: {"stats": variants[v]["stats"], "te_pooled": variants[v]["te_pooled"],
                         "te_pooled_note": ("process_new_config's pooled block; its "
                                            "even_spread_reference is 1/(level M - 1) = 1/100 "
                                            "from level.json M = 101; the reading against 1/99 "
                                            "is in stats"),
                         "rows_check": variants[v]["rows_check"],
                         "wall_s": variants[v]["wall_s"],
                         "per_pair": pair_list(variants[v]["rows"])} for v in VARIANTS},
        "k1_comparison": k1,
        "carry_rule": car, "carried": car["carried"],
        "candidate_directories_planned": [name_of(2)] + [name_of(p) for p in car["carried"]],
        "candidate_directories_status": "written after this file's first write",
    })
    vm2, mm2 = ps.manifests()
    if vm2["manifest_hash"] != vm["manifest_hash"] or mm2["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    doc["data_provenance_after"] = ps.provenance_record(vm2, mm2)
    doc["written_at_utc"] = now_utc()
    doc["wall_s"] = round(time.time() - t_start, 2)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    ps.write_json(PILOT_R1_JSON, doc)
    PILOT_R1_MD.write_text(markdown(doc))
    first = {"written_at_utc": doc["written_at_utc"], "sha256": ps.sha256_file(PILOT_R1_JSON),
             "bytes": PILOT_R1_JSON.stat().st_size,
             "mtime_utc": iso_epoch(PILOT_R1_JSON.stat().st_mtime)}
    first_md = {"sha256": ps.sha256_file(PILOT_R1_MD), "bytes": PILOT_R1_MD.stat().st_size,
                "mtime_utc": iso_epoch(PILOT_R1_MD.stat().st_mtime)}
    first_epoch = max(PILOT_R1_JSON.stat().st_mtime, PILOT_R1_MD.stat().st_mtime)
    print(f"wrote {ps.rel(PILOT_R1_JSON)} ({first['bytes']} bytes) and {ps.rel(PILOT_R1_MD)} at "
          f"{doc['written_at_utc']}", flush=True)

    # Step 5: candidate directories
    dirs = {}
    for p in [2] + list(car["carried"]):
        name = name_of(p)
        rec = write_candidate(p, tg["base"], tg["targets"][f"fd{p}"], vm, mm, hashes, command,
                              fd2_level)
        te.SCREEN_ROOT = CONTROL
        te.process_new_config(name, vm, mm, hashes, f"{command} ({name} target-error files)")
        rec["rows_check"] = rows_check(CONTROL / name)
        postprocess_te(CONTROL / name, mm)
        rows, _ = pp.read_pairs(CONTROL / name, classes)
        rec["e_vs_pilot_r1"] = pp.compare_e(rows, variants[f"fd{p}"]["rows"])
        if rec["e_vs_pilot_r1"]["e_equal"] != N_PAIRS:
            raise SystemExit(f"{name}: per-pair e equals pilot-r1's at "
                             f"{rec['e_vs_pilot_r1']['e_equal']} of {N_PAIRS}")
        st = (CONTROL / name).stat()
        birth = getattr(st, "st_birthtime", None)
        rec["dir_birthtime_utc"] = iso_epoch(birth) if birth is not None else None
        rec["created_after_pilot_r1_json_first_write"] = (bool(birth > first_epoch)
                                                          if birth is not None else None)
        rec["target_error_files_sha256"] = {
            ps.rel(f): ps.sha256_file(f) for f in (CONTROL / name / "target_error.json",
                                                   CONTROL / name / "data-bm" / "target_error.json",
                                                   CONTROL / name / "target_error_structure.json")}
        rec["level_json_sha256"] = ps.sha256_file(CONTROL / name / "level.json")
        rec["bytes"] = ps.dir_bytes(CONTROL / name)
        dirs[name] = rec
        print(f"wrote {rec['dir']} ({rec['bytes']} bytes); e equal to pilot-r1 at "
              f"{rec['e_vs_pilot_r1']['e_equal']} of {N_PAIRS}; previous-directory check "
              f"{rec['previous_directory_check'].get('all_equal')}; selection "
              f"{rec['selection_equations_per_seed']}", flush=True)
    vm3, mm3 = ps.manifests()
    if vm3["manifest_hash"] != vm["manifest_hash"] or mm3["manifest_hash"] != mm["manifest_hash"]:
        raise SystemExit("a manifest changed during the run")
    ro_after = tree_sha256(list(READ_ONLY_DIRS) + [PILOT_JSON, PILOT_MD])
    ro_ok = ro_after == ro_before
    if not ro_ok:
        raise SystemExit("a read-only file under fd2, fd6, fd8, pilot.json or pilot.md changed")
    doc["candidate_directories"] = {
        "pilot_r1_json_first_write": first, "pilot_r1_md_first_write": first_md,
        "directories": dirs, "data_provenance_end": ps.provenance_record(vm3, mm3),
        "read_only_unchanged": {"paths": [ps.rel(p) for p in READ_ONLY_DIRS]
                                + [ps.rel(PILOT_JSON), ps.rel(PILOT_MD)],
                                "files_compared": len(ro_before), "sha256_equal": ro_ok},
        "updated_at_utc": now_utc(),
        "note": ("this block was appended after the candidate directories were written; every "
                 "other field is as first written (sha256 above is of the first-written file)")}
    total_wall = round(time.time() - t_start, 2)
    doc["candidate_directories"]["wall_s_total"] = total_wall
    ps.write_json(PILOT_R1_JSON, doc)
    PILOT_R1_MD.write_text(markdown(doc))
    written = {ps.rel(p): (p.stat().st_size if p.is_file() else ps.dir_bytes(p))
               for p in [PILOT_R1_JSON, PILOT_R1_MD] + [CONTROL / n for n in dirs]}
    print(f"bytes written: {sum(written.values())} {written}", flush=True)
    print(f"wall {total_wall} s", flush=True)
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_e_pilot_r1", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_e_pilot_r1"]
                       + list(sys.argv[1:] if argv is None else argv))
    return run(command)


if __name__ == "__main__":
    raise SystemExit(main())
