"""Restart pooling: one selection per equation from the union of several runs' stored Pareto fronts.

    .venv/bin/python -m srcontrol.pool --group <run dir> [<run dir> ...] [--group ...] --out <json>
    options: --grouping <name>   every --group after it belongs to grouping <name> (groups given
                                 before any --grouping belong to grouping "default")
             --check-score <score.json>
                                 compare every 1-run group with that run's entry in a
                                 srcontrol.score output (verdicts and selected rows, all rules)

Pooled front for one (group, equation): the rows of hof/<model>__<variable>.json -> hall_of_fame
(the rows srcontrol.score reads) of every run of the group; all runs of a group must share the sample
(seed and directory; checked). Of the union, per complexity the row with the lowest loss is kept
(equal losses: the row of the first run in group order); of those, in complexity order, a row is
kept only if its loss is strictly lower than the loss of every kept row of lower complexity (the
non-dominated rows). A NaN loss counts as +inf. The pooled front is in ascending complexity order.

Selection rules pysr_best, accuracy and exact_floor are srcontrol.score.RULES applied to the pooled
front unchanged, with var(y) from srcontrol.score.target_variance on the shared sample; the chosen
row is converted and scored by srcontrol.score.score_equation (skeleton scorer
srcontrol.recovery.recovered). Selection reads (complexity, loss, expression) and var(y) only;
the deposited equation enters only through the verdict.

Per group the output also holds, per equation and rule, each member run's own single-front selection
and verdict (srcontrol.score.score_equation on that run's front, as srcontrol.score scores it) and
their union over members ("member_union": an equation counts if any member recovers it; an oracle
upper bound, not a model-agnostic count), with the equations where pooled and union verdicts differ.

Per grouping: counts overall/mass_action/saturating per group and rule, and the minimum over its
groups (each column independently). Output: the --out JSON (under runs/). This module imports
neither pysr nor roadrunner.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

from srcontrol.recovery import MODELS_PATH, _manifest_hash
from srcontrol.score import (CLASSES, EXACT_FLOOR_REL_MSE, RULE_TEXT, RULES, RUNS_DIR, _clean,
                             _rel, _sample_dir, score_equation, target_variance)

POOLING_TEXT = (
    "union of the stored hall_of_fame rows of every run in the group (same sample); per complexity "
    "the lowest loss (equal losses: first run in group order); then, in complexity order, only rows "
    "with loss strictly below every kept lower-complexity row (non-dominated); NaN loss = +inf")
MEMBER_FIELDS = ("selected_index", "complexity", "loss", "relative_mse", "equation", "expression",
                 "verdict", "branch", "error")


# ---------------------------------------------------------------------------------------------
# Runs and fronts
# ---------------------------------------------------------------------------------------------


def load_run(run: Path, manifest_hash: str) -> dict:
    meta = json.loads((run / "run_meta.json").read_text())
    if meta["manifest_hash"] != manifest_hash:
        raise SystemExit(f"{run}: fit manifest_hash {meta['manifest_hash']} differs from data/ "
                         f"{manifest_hash}")
    config = meta["config"]["content"]
    return {
        "path": run,
        "run": _rel(run),
        "config": config.get("name"),
        "config_sha256_canonical_json": meta["config"]["sha256_canonical_json"],
        "random_state": meta["random_state"],
        "sample_seed": meta["sample"]["seed"],
        "sample_path": meta["sample"]["path"],
        "sample_dir": _sample_dir(meta),
        "fit_status": meta.get("status"),
        "fit_manifest_hash": meta["manifest_hash"],
    }


def load_front(run: dict, model: dict, variable: str, n_rows: int) -> dict | None:
    """The run's stored hall-of-fame file for one equation (None without one), with the checks
    srcontrol.score applies."""
    hof_path = run["path"] / "hof" / f"{model['model_id']}__{variable}.json"
    if not hof_path.exists():
        return None
    hof = json.loads(hof_path.read_text())
    if list(hof["variable_names"].values()) != list(model["dynamic_species"]):
        raise SystemExit(f"{hof_path}: variable names {hof['variable_names']} differ from "
                         f"dynamic_species {model['dynamic_species']}")
    if hof.get("rows") is not None and int(hof["rows"]) != n_rows:
        raise SystemExit(f"{hof_path}: fitted on {hof['rows']} rows, sample has {n_rows}")
    for key, expected in (("random_state", run["random_state"]), ("sample_seed", run["sample_seed"])):
        if hof.get(key) is not None and hof[key] != expected:
            raise SystemExit(f"{hof_path}: {key} {hof[key]} differs from run_meta {expected}")
    return {"front": hof["hall_of_fame"], "variable_names": hof["variable_names"]}


def _loss_key(loss: float) -> float:
    return math.inf if math.isnan(loss) else loss


def pooled_front(fronts: list[tuple[str, list[dict]]]) -> list[dict]:
    """Non-dominated rows of the union of the fronts, ascending complexity. `fronts` is
    [(run, hall_of_fame rows)] in group order."""
    best: dict[int, dict] = {}
    for run, front in fronts:
        for i, row in enumerate(front):
            c, loss = int(row["complexity"]), float(row["loss"])
            if c not in best or _loss_key(loss) < _loss_key(best[c]["loss"]):
                best[c] = {"complexity": c, "loss": loss, "equation": row["equation"],
                           "source_run": run, "source_index": i}
    kept, floor = [], math.inf
    for c in sorted(best):
        row = best[c]
        if _loss_key(row["loss"]) < floor:
            kept.append(row)
            floor = _loss_key(row["loss"])
    return kept


def _rel_mse(loss, var_y: float):
    if loss is None or not var_y > 0:
        return None
    return float(loss) / var_y


# ---------------------------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------------------------


class Scorer:
    """Scores groups; caches each member run's single-front results (a run appears in several
    groups)."""

    def __init__(self, models: list[dict]):
        self.models = models
        self._member: dict[tuple, dict] = {}
        self._fronts: dict[tuple, dict | None] = {}

    def front(self, run: dict, model: dict, variable: str, n_rows: int) -> dict | None:
        key = (run["run"], model["model_id"], variable)
        if key not in self._fronts:
            self._fronts[key] = load_front(run, model, variable, n_rows)
        return self._fronts[key]

    def member(self, run: dict, model: dict, eq: dict, var_y: float, n_rows: int) -> dict:
        key = (run["run"], model["model_id"], eq["variable"])
        if key not in self._member:
            hof = self.front(run, model, eq["variable"], n_rows)
            if hof is None:
                res = {rule: {"selected_index": None, "verdict": False,
                              "error": "no hall of fame file"} for rule in RULES}
            else:
                res = {}
                for rule in RULES:
                    out = score_equation(hof["front"], hof["variable_names"],
                                         list(model["dynamic_species"]),
                                         eq["deposited_rhs"], rule, var_y)
                    out["relative_mse"] = _rel_mse(out.get("loss"), var_y)
                    res[rule] = {k: out.get(k) for k in MEMBER_FIELDS if k in out}
            self._member[key] = res
        return self._member[key]

    def group(self, label: str, runs: list[dict]) -> dict:
        seeds = {r["sample_seed"] for r in runs}
        dirs = {str(r["sample_dir"].resolve()) for r in runs}
        if len(seeds) != 1 or len(dirs) != 1:
            raise SystemExit(f"group {label}: runs do not share one sample: seeds {sorted(seeds)}, "
                             f"directories {sorted(dirs)}")
        if len({r["run"] for r in runs}) != len(runs):
            raise SystemExit(f"group {label}: a run appears twice")
        sample_dir = runs[0]["sample_dir"]
        rows = []
        for model in self.models:
            species = list(model["dynamic_species"])
            for eq in model["equations"]:
                var_y, n_rows = target_variance(sample_dir, model, eq["variable"])
                fronts, name_maps = [], []
                for r in runs:
                    hof = self.front(r, model, eq["variable"], n_rows)
                    if hof is not None:
                        fronts.append((r["run"], hof["front"]))
                        name_maps.append(hof["variable_names"])
                if any(m != name_maps[0] for m in name_maps):
                    raise SystemExit(f"group {label} {model['model_id']}:{eq['variable']}: member "
                                     f"variable-name mappings differ: {name_maps}")
                names = name_maps[0] if name_maps else {}
                pooled = pooled_front(fronts)
                per_rule = {}
                for rule in RULES:
                    out = score_equation(pooled, names, species, eq["deposited_rhs"], rule, var_y)
                    i = out.pop("selected_index")
                    chosen = {"pooled_index": i}
                    if i is not None:
                        chosen.update({"source_run": pooled[i]["source_run"],
                                       "source_index": pooled[i]["source_index"]})
                    chosen.update(out)
                    chosen["relative_mse"] = _rel_mse(out.get("loss"), var_y)
                    members = {r["run"]: self.member(r, model, eq, var_y, n_rows)[rule]
                               for r in runs}
                    per_rule[rule] = {
                        "pooled": chosen,
                        "members": members,
                        "member_union_verdict": any(m["verdict"] for m in members.values()),
                    }
                rows.append({
                    "model_id": model["model_id"], "variable": eq["variable"],
                    "kinetic_class": eq["kinetic_class"], "deposited_rhs": eq["deposited_rhs"],
                    "target_variance": var_y, "target_rows": n_rows,
                    "member_front_sizes": {run: len(f) for run, f in fronts},
                    "union_rows": sum(len(f) for _, f in fronts),
                    "pooled_front_size": len(pooled),
                    "rules": per_rule,
                })
        return self._summarize(label, runs, rows)

    def _summarize(self, label: str, runs: list[dict], rows: list[dict]) -> dict:
        def counts(verdict) -> dict:
            out = {}
            for rule in RULES:
                c = {"overall": sum(bool(verdict(r, rule)) for r in rows)}
                for cls in CLASSES:
                    c[cls] = sum(bool(verdict(r, rule)) for r in rows if r["kinetic_class"] == cls)
                out[rule] = c
            return out

        def diff_entry(r: dict, rule: str) -> dict:
            p = r["rules"][rule]["pooled"]
            return {
                "equation": f"{r['model_id']}:{r['variable']}",
                "kinetic_class": r["kinetic_class"],
                "pooled": {k: p.get(k) for k in ("source_run", "source_index", "complexity",
                                                  "loss", "relative_mse", "branch", "verdict",
                                                  "expression")},
                "members": {run: {k: m.get(k) for k in ("selected_index", "complexity", "loss",
                                                         "relative_mse", "branch", "verdict",
                                                         "expression")}
                            for run, m in r["rules"][rule]["members"].items()},
            }

        differences = {}
        for rule in RULES:
            differences[rule] = {
                "union_not_pooled": [diff_entry(r, rule) for r in rows
                                     if r["rules"][rule]["member_union_verdict"]
                                     and not r["rules"][rule]["pooled"]["verdict"]],
                "pooled_not_union": [diff_entry(r, rule) for r in rows
                                     if r["rules"][rule]["pooled"]["verdict"]
                                     and not r["rules"][rule]["member_union_verdict"]],
            }
        errors = {rule: [f"{r['model_id']}:{r['variable']}: {r['rules'][rule]['pooled']['error']}"
                         for r in rows if r["rules"][rule]["pooled"].get("error")] for rule in RULES}
        return {
            "label": label,
            "members": [{k: r[k] for k in ("run", "config", "config_sha256_canonical_json",
                                           "random_state", "sample_seed", "sample_path",
                                           "fit_status", "fit_manifest_hash")} for r in runs],
            "random_states": [r["random_state"] for r in runs],
            "sample_seed": runs[0]["sample_seed"],
            "totals": {"overall": len(rows),
                       **{c: sum(r["kinetic_class"] == c for r in rows) for c in CLASSES}},
            "counts": counts(lambda r, rule: r["rules"][rule]["pooled"]["verdict"]),
            "member_counts": {
                run["run"]: counts(lambda r, rule, run=run["run"]:
                                   r["rules"][rule]["members"][run]["verdict"])
                for run in runs},
            "member_union_counts": counts(lambda r, rule: r["rules"][rule]["member_union_verdict"]),
            "exact_floor_branches": {
                b: sum(r["rules"]["exact_floor"]["pooled"].get("branch") == b for r in rows)
                for b in ("floor", "pysr_best_fallback")},
            "chosen_source_runs": {
                rule: {run["run"]: sum(r["rules"][rule]["pooled"].get("source_run") == run["run"]
                                       for r in rows) for run in runs} for rule in RULES},
            "rows_removed_by_pooling": sum(r["union_rows"] - r["pooled_front_size"] for r in rows),
            "pooled_vs_member_union": differences,
            "errors": errors,
            "equations": rows,
        }


def _label(runs: list[dict], taken: set[str]) -> str:
    states = {r["random_state"] for r in runs}
    base = (f"rs{runs[0]['random_state']}-s{runs[0]['sample_seed']}" if len(states) == 1
            else f"s{runs[0]['sample_seed']}")
    label, n = base, 2
    while label in taken:
        label, n = f"{base}-{n}", n + 1
    return label


def _minimum(groups: list[dict], key: str) -> dict:
    return {rule: {k: min(g[key][rule][k] for g in groups) for k in ("overall", *CLASSES)}
            for rule in RULES}


# ---------------------------------------------------------------------------------------------
# 1-run check against srcontrol.score output
# ---------------------------------------------------------------------------------------------

CHECK_FIELDS = ("verdict", "selected_index", "complexity", "loss", "equation", "expression")


def check_single_runs(score_path: Path, groupings: dict) -> dict:
    ref = json.loads(score_path.read_text())
    by_run = {r["run"]: r for r in ref["runs"]}
    entries, n_comparisons, n_diff = [], 0, 0
    for gname, grouping in groupings.items():
        for group in grouping["groups"]:
            if len(group["members"]) != 1:
                continue
            run = group["members"][0]["run"]
            if run not in by_run:
                entries.append({"grouping": gname, "run": run,
                                "differences": [f"run not in {_rel(score_path)}"]})
                n_diff += 1
                continue
            refeqs = {(e["model_id"], e["variable"]): e for e in by_run[run]["equations"]}
            diffs = []
            for eq in group["equations"]:
                ref_eq = refeqs.get((eq["model_id"], eq["variable"]))
                name = f"{eq['model_id']}:{eq['variable']}"
                if ref_eq is None:
                    diffs.append({"equation": name, "difference": "equation not in score.json"})
                    continue
                for rule in RULES:
                    p = _clean(eq["rules"][rule]["pooled"])
                    q = ref_eq["rules"][rule]
                    pooled_vals = dict(p, selected_index=p.get("source_index"))
                    fields = CHECK_FIELDS + (("branch",) if rule == "exact_floor" else ())
                    n_comparisons += 1
                    bad = {f: {"pool": pooled_vals.get(f), "score_json": q.get(f)}
                           for f in fields if pooled_vals.get(f) != q.get(f)}
                    if bad:
                        diffs.append({"equation": name, "rule": rule, "fields": bad})
            counts_equal = group["counts"] == by_run[run]["counts"]
            if not counts_equal:
                diffs.append({"counts": {"pool": group["counts"],
                                         "score_json": by_run[run]["counts"]}})
            n_diff += len(diffs)
            entries.append({
                "grouping": gname, "run": run,
                "random_state": group["members"][0]["random_state"],
                "sample_seed": group["members"][0]["sample_seed"],
                "rows_removed_by_pooling": group["rows_removed_by_pooling"],
                "counts_pool": group["counts"], "counts_score_json": by_run[run]["counts"],
                "counts_equal": counts_equal,
                "differences": diffs,
            })
    return {
        "reference": _rel(score_path),
        "reference_manifest_hash": ref.get("manifest_hash"),
        "compared_fields": list(CHECK_FIELDS) + ["branch (exact_floor)"],
        "n_runs_checked": len(entries),
        "n_comparisons": n_comparisons,
        "n_differences": n_diff,
        "runs": entries,
    }


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


class _GroupAction(argparse.Action):
    """--grouping <name> opens a grouping; --group <runs...> appends a group to the current one."""

    def __call__(self, parser, namespace, values, option_string=None):
        groupings = getattr(namespace, self.dest) or []
        if option_string == "--grouping":
            if any(name == values for name, _ in groupings):
                parser.error(f"grouping {values!r} given twice")
            groupings.append((values, []))
        else:
            if not groupings:
                groupings.append(("default", []))
            groupings[-1][1].append(list(values))
        setattr(namespace, self.dest, groupings)


def _resolve_out(out: str) -> Path:
    path = (Path(out) if Path(out).is_absolute() else Path.cwd() / out).resolve()
    if RUNS_DIR.resolve() not in path.parents:
        raise SystemExit(f"--out must be under {RUNS_DIR}; got {path}")
    return path


def _fmt(c: dict) -> str:
    return f"{c['overall']}/{c['mass_action']}/{c['saturating']}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.pool", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grouping", dest="groupings", action=_GroupAction,
                        help="name of the grouping that the following --group options belong to")
    parser.add_argument("--group", dest="groupings", nargs="+", action=_GroupAction,
                        help="run directories (srcontrol.fit) pooled as one group")
    parser.add_argument("--out", required=True, help="output JSON under runs/")
    parser.add_argument("--check-score", help="srcontrol.score output to compare 1-run groups with")
    args = parser.parse_args(argv)
    if not args.groupings or any(not groups for _, groups in args.groupings):
        parser.error("every grouping needs at least one --group")
    for _, groups in args.groupings:
        for group in groups:
            for r in group:
                if not (Path(r) / "run_meta.json").is_file():
                    parser.error(f"no run_meta.json in {r}")
    out = _resolve_out(args.out)

    manifest_hash = _manifest_hash()
    models = [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]
    scorer = Scorer(models)
    runs_cache: dict[str, dict] = {}

    def run_info(path: str) -> dict:
        key = str(Path(path).resolve())
        if key not in runs_cache:
            runs_cache[key] = load_run(Path(path), manifest_hash)
        return runs_cache[key]

    groupings = {}
    for gname, groups in args.groupings:
        results, taken = [], set()
        for group in groups:
            runs = [run_info(r) for r in group]
            label = _label(runs, taken)
            taken.add(label)
            results.append(scorer.group(label, runs))
        groupings[gname] = {
            "n_groups": len(results),
            "counts_per_group": {g["label"]: g["counts"] for g in results},
            "minimum_over_groups": _minimum(results, "counts"),
            "member_union_counts_per_group": {g["label"]: g["member_union_counts"]
                                              for g in results},
            "member_union_minimum_over_groups": _minimum(results, "member_union_counts"),
            "groups": results,
        }

    command = ["python -m srcontrol.pool"]
    for gname, groups in args.groupings:
        if gname != "default" or len(args.groupings) > 1:
            command += ["--grouping", gname]
        for group in groups:
            command += ["--group", *group]
    command += ["--out", args.out] + (["--check-score", args.check_score] if args.check_score else [])
    summary = {
        "command": " ".join(command),
        "manifest_hash": manifest_hash,
        "pooling": POOLING_TEXT,
        "rules": RULE_TEXT,
        "exact_floor_relative_mse": EXACT_FLOOR_REL_MSE,
        "member_union_note": ("member_union: an equation counts if any member run's own "
                              "single-front selection recovers it; an oracle upper bound, not a "
                              "model-agnostic count"),
        "minimum_note": "minimum over the groups of a grouping, each column independently",
        "groupings": groupings,
    }
    if args.check_score:
        summary["check"] = check_single_runs(Path(args.check_score), groupings)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(summary), indent=2) + "\n")

    print(f"manifest_hash {manifest_hash}")
    print("counts overall/mass_action/saturating; pooled | member union")
    for gname, grouping in groupings.items():
        print(f"grouping {gname} ({grouping['n_groups']} group(s))")
        for g in grouping["groups"]:
            members = ", ".join(f"{m['run']} (config {m['config']}, random_state "
                                f"{m['random_state']}, sample seed {m['sample_seed']})"
                                for m in g["members"])
            print(f"  group {g['label']}: {members}")
            for rule in RULES:
                d = g["pooled_vs_member_union"][rule]
                print(f"    {rule}: pooled {_fmt(g['counts'][rule])} | member union "
                      f"{_fmt(g['member_union_counts'][rule])}; union-not-pooled "
                      f"{len(d['union_not_pooled'])}, pooled-not-union "
                      f"{len(d['pooled_not_union'])}; errors {len(g['errors'][rule])}")
                for e in g["errors"][rule]:
                    print(f"      error {e}")
            b = g["exact_floor_branches"]
            print(f"    exact_floor branches: floor {b['floor']}, pysr_best_fallback "
                  f"{b['pysr_best_fallback']}; rows removed by pooling "
                  f"{g['rows_removed_by_pooling']}")
        for rule in RULES:
            print(f"  minimum over groups, {rule}: pooled "
                  f"{_fmt(grouping['minimum_over_groups'][rule])} | member union "
                  f"{_fmt(grouping['member_union_minimum_over_groups'][rule])}")
    if args.check_score:
        chk = summary["check"]
        print(f"check against {chk['reference']}: {chk['n_runs_checked']} run(s), "
              f"{chk['n_comparisons']} (equation, rule) comparisons, {chk['n_differences']} "
              f"difference(s)")
        for e in chk["runs"]:
            for d in e["differences"]:
                print(f"  {e['run']}: {json.dumps(_clean(d))}")
    print(f"wrote {_rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
