"""perturb-d revised screen generator.

Wrapper around srcontrol.perturb_d_screen, imported unchanged. In this process only it rebinds
that module's M_SET = (11, 51, 101), N_SET = (10, 50, 100), D_SET = (1, 2, 5, 10), REUSED (the three
perturb-c m levels m11, m51, m101 as m<M>-n10-d1) and loaded_module_hashes (adds this
file's sha256, since it runs as __main__). srcontrol/perturb_d_screen.py is not modified.

    .venv/bin/python -m srcontrol.perturb_d_screen_r1 source --d 5 10
        # N = 100 source per (d, seed, model) on the 1601-point grid, as generate_sources of srcontrol.perturb_d_screen:
        # runs/perturb-d/screen/source/d<d>/s<seed>/ (refuses if meta.json exists)
    .venv/bin/python -m srcontrol.perturb_d_screen_r1 configs
        # writes the configuration directories of the revised set that do not
        # exist (expected exactly 24; stops before writing if the count differs)
    .venv/bin/python -m srcontrol.perturb_d_screen_r1 record
        # runs/perturb-d/screen/generation-r1.json and generation-r1.md over all 36 configurations

Imports neither pysr nor any deposited_rhs reader.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

import srcontrol.perturb_d_screen as ps

assert "pysr" not in sys.modules

WRAPPER = "srcontrol/perturb_d_screen_r1.py"
M_SET = (11, 51, 101)
N_SET = (10, 50, 100)
D_SET = (1, 2, 5, 10)
REUSED = {(m, 10, 1): f"runs/perturb-c/m/m{m}" for m in M_SET}
KEPT = [(m, n, d) for m in M_SET for (n, d) in ((100, 1), (100, 2), (10, 2))]
NEW_D = (5, 10)
N_NEW_EXPECTED = 24
GEN_JSON = ps.SCREEN / "generation-r1.json"
GEN_MD = ps.SCREEN / "generation-r1.md"
REL_TOL = 1e-12

# --- rebinding, this process only --------------------------------------------------------------
_orig_hashes = ps.loaded_module_hashes


def _hashes_with_wrapper() -> dict:
    out = _orig_hashes()
    out[WRAPPER] = ps.sha256_file(ps.REPO_ROOT / WRAPPER)
    return dict(sorted(out.items()))


ps.M_SET, ps.N_SET, ps.D_SET, ps.REUSED = M_SET, N_SET, D_SET, REUSED
ps.loaded_module_hashes = _hashes_with_wrapper


def all_36() -> list[tuple[int, int, int]]:
    return [(m, n, d) for m in M_SET for n in N_SET for d in D_SET]


def new_configs() -> list[tuple[int, int, int]]:
    return [c for c in ps.all_configs() if c not in KEPT]


# ---------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------


def configs(command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    t0 = time.time()
    vm, mm = ps.manifests()
    todo_all = ps.all_configs()
    if len(todo_all) != 33:
        raise SystemExit(f"{len(todo_all)} configurations to fit, expected 33")
    todo = [c for c in todo_all if not (ps.SCREEN / ps.config_name(*c)).exists()]
    existing = sorted(ps.config_name(*c) for c in todo_all if c not in todo)
    if len(todo) != N_NEW_EXPECTED or sorted(todo) != sorted(new_configs()):
        raise SystemExit(f"{len(todo)} configuration directories absent, expected "
                         f"{N_NEW_EXPECTED}; existing {existing}")
    import srcontrol.perturb_c_bm_fit  # noqa: F401  (loaded by selection_check; pysr not imported)
    import srcontrol.perturb_c_fit  # noqa: F401
    assert "pysr" not in sys.modules
    tables = ps.model_tables()
    hashes = ps.loaded_module_hashes()
    for i, (m, n, d) in enumerate(todo):
        ps.write_config(m, n, d, tables, vm, mm, hashes, command)
        print(f"[{i + 1}/{len(todo)}] wrote {ps.config_name(m, n, d)}", flush=True)
    print(f"configs wall {round(time.time() - t0, 1)} s", flush=True)


# ---------------------------------------------------------------------------------------------
# Generation record
# ---------------------------------------------------------------------------------------------


def record(command: str) -> None:
    assert "roadrunner" not in sys.modules and "pysr" not in sys.modules
    vm, mm = ps.manifests()
    new = new_configs()
    problems = [p for cfg in ps.all_configs() for p in ps.verify_config_dir(*cfg)]
    sel = ps.selection_check(*new[0])
    rows, cfg_failures, ratio_max = [], [], None
    for (m, n, d) in all_36():
        name = ps.config_name(m, n, d)
        if (m, n, d) in REUSED:
            ldir = ps.REPO_ROOT / REUSED[(m, n, d)]
            status = "reused"
        else:
            ldir = ps.SCREEN / name
            status = "kept" if (m, n, d) in KEPT else "new"
        lpath = ldir / "level.json"
        level = json.loads(lpath.read_text())
        row = {"config_id": name, "M": m, "N": n, "d": d, "P": 25.0 / d, "status": status,
               "path": ps.rel(ldir), "level_json": ps.rel(lpath),
               "level_json_sha256": ps.sha256_file(lpath),
               "rows_per_equation": n * (m - 1), "fitted": (m, n, d) not in REUSED}
        rows.append(row)
        for grp in ("samples", "samples_bm"):
            for skey, s in level[grp].items():
                for mid, pm in s["per_model"].items():
                    ratio = pm["draws"] / (10 * n)
                    if ratio_max is None or ratio > ratio_max["ratio"]:
                        ratio_max = {"config_id": name, "seed": s["seed"], "model_id": mid,
                                     "draws": pm["draws"], "N": n, "ratio": ratio}
                    if pm["failures"]:
                        cfg_failures.append({"config_id": name, "seed": s["seed"],
                                             "model_id": mid, "draws": pm["draws"],
                                             "failures": pm["failures"],
                                             "replicates": pm["replicates"]})
    src_failures, src_wall, src_cmds = [], {}, []
    for d in D_SET:
        for seed in ps.ROOT_SEEDS:
            meta = json.loads((ps.source_dir(d, seed) / "meta.json").read_text())
            src_wall[f"d{d}/s{seed}"] = meta["wall_s"]
            if meta["command"] not in src_cmds:
                src_cmds.append(meta["command"])
            for mid, r in meta["models"].items():
                if r["failures"]:
                    src_failures.append({"d": d, "seed": seed, "model_id": mid,
                                         "draws": r["draws"], "failures": r["failures"],
                                         "replicates": r["replicates"],
                                         "failure_reasons": r["failure_reasons"]})
    new_bytes = {ps.config_name(*c): ps.dir_bytes(ps.SCREEN / ps.config_name(*c)) for c in new}
    src_bytes = {f"d{d}": ps.dir_bytes(ps.SOURCE / f"d{d}") for d in NEW_D}
    gen = {
        "design": {"M": list(M_SET), "N": list(N_SET), "d": list(D_SET), "P": "25/d",
                   "configurations": 36, "fitted": 33, "reused": 3},
        "commands": src_cmds[-1:] + [".venv/bin/python -m srcontrol.perturb_d_screen_r1 configs",
                                     command],
        "commands_note": "source command of d = 5, 10; the d = 1, 2 sources are those of the initial "
                         "screen design",
        "configurations": rows,
        "counts": {"new": len(new), "kept": len(KEPT), "reused": len(REUSED),
                   "verification_problems": problems},
        "not_rewritten": ["runs/perturb-d/screen/generation.json",
                          "runs/perturb-d/screen/generation.md"],
        "source": {"root": ps.rel(ps.SOURCE), "d": list(D_SET), "new_d": list(NEW_D),
                   "replicates": ps.N_SRC, "draw_cap": ps.DRAW_CAP, "wall_s": src_wall},
        "source_models_with_failures": src_failures,
        "configuration_models_with_failures": cfg_failures,
        "largest_draws_over_10N": ratio_max,
        "selection_check": sel,
        "disk": {"new_configuration_bytes": new_bytes,
                 "new_configuration_bytes_total": sum(new_bytes.values()),
                 "new_source_bytes": src_bytes, "new_source_bytes_total": sum(src_bytes.values()),
                 "bytes_total": sum(new_bytes.values()) + sum(src_bytes.values()),
                 "rule": "apparent size (sum of st_size)"},
        "seed_record": {"root_seeds": list(ps.ROOT_SEEDS), "derivation": ps.SEED_DERIVATION,
                        "scale": {f"d{d}": 1.0 / d for d in D_SET}, "pysr_random_state": None},
        **ps.provenance_record(vm, mm), "sha256": ps.loaded_module_hashes(),
    }
    ps.write_json(GEN_JSON, gen)
    lines = ["# Revised screen sample generation", "",
             "Commands, in order:", "", "```"] + gen["commands"] + ["```", "",
             f"Data provenance: data/verify_manifest.py exit {vm['exit_code']}, manifest_hash "
             f"`{vm['manifest_hash']}`; runs/perturb-c/models/ manifest_hash "
             f"`{mm['manifest_hash']}`.", "",
             f"Configurations: 36 = {len(new)} new, {len(KEPT)} kept from the initial design, {len(REUSED)} reused "
             f"from perturb-c (verification problems: {len(problems)}).", "",
             "| configuration | status | rows/eq | level.json | sha256 |", "|---|---|---|---|---|"]
    lines += [f"| {r['config_id']} | {r['status']} | {r['rows_per_equation']} | "
              f"`{r['level_json']}` | `{r['level_json_sha256'][:16]}...` |" for r in rows]
    lines += ["", f"Fit-wrapper equation selection on {sel['configuration']} s80007: perturb_c_fit "
              f"{sel['perturb_c_fit']['equations']}, perturb_c_bm_fit "
              f"{sel['perturb_c_bm_fit']['equations']}.", "",
              "Source (N = 100, cap 1000) models with a failure:", "",
              "| d | seed | model | draws | failures | replicates |", "|---|---|---|---|---|---|"]
    lines += [f"| {f['d']} | {f['seed']} | {f['model_id']} | {f['draws']} | {f['failures']} | "
              f"{f['replicates']} |" for f in src_failures]
    lines += ["", "Configuration models with a failure (draws = index of the N-th kept draw + 1):",
              "", "| configuration | seed | model | draws | failures | replicates |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {f['config_id']} | {f['seed']} | {f['model_id']} | {f['draws']} | "
              f"{f['failures']} | {f['replicates']} |" for f in cfg_failures]
    rm = ratio_max
    lines += ["", f"Largest draws / (10 N): {rm['ratio']:.3f} ({rm['config_id']}, s{rm['seed']}, "
              f"{rm['model_id']}, draws {rm['draws']}, N {rm['N']}).", "",
              f"Disk (apparent): 24 new configurations {gen['disk']['new_configuration_bytes_total']} "
              f"bytes; sources d5, d10 {gen['disk']['new_source_bytes_total']} bytes; total "
              f"{gen['disk']['bytes_total']} bytes.", "",
              f"Script sha256: `{WRAPPER}` `{gen['sha256'][WRAPPER]}`; "
              f"`{ps.MODULE}` `{gen['sha256'][ps.MODULE]}`.", "",
              "Random seeds: root seeds 80007, 80008, 80009; " + ps.SEED_DERIVATION + "; scale 1/d; no PySR "
              "random_state (no fit run).", ""]
    GEN_MD.write_text("\n".join(lines))
    print(f"wrote {ps.rel(GEN_JSON)}, {ps.rel(GEN_MD)}; problems {len(problems)}; selection "
          f"{sel['ok']}; bytes {gen['disk']['bytes_total']}; ratio max {rm['ratio']:.3f}",
          flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srcontrol.perturb_d_screen_r1", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("--d", type=int, nargs="+", required=True)
    sub.add_parser("configs")
    sub.add_parser("record")
    args = ap.parse_args(argv)
    command = " ".join([".venv/bin/python -m srcontrol.perturb_d_screen_r1"]
                       + list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "source":
        bad = [d for d in args.d if d not in NEW_D]
        if bad:
            ap.error(f"--d values {bad} not in {NEW_D}")
        ps.generate_sources(args.d, command)
    elif args.cmd == "configs":
        configs(command)
    else:
        record(command)
    assert "pysr" not in sys.modules
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
