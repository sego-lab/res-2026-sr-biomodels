"""Production scoring entry point: pooled restarts, exact_floor, output step.

    .venv/bin/python -m srcontrol.pooled_score --pool <run dir> [<run dir> ...] [--pool ...] \\
        --out <dir under runs/> [--selection-floor FLOOR] [--tau TAU]
        [--thresholds <target_error.json>] [--selection-rule floor|relative] [--k K]
        [--thresholds-key-by-seed]

--selection-floor replaces srcontrol.score.EXACT_FLOOR_REL_MSE (1e-20) in the selection rule and
--tau replaces srcontrol.gap_report.TAU_DETECT (1.49e-8) in the output step and in the scorer's
false-positive check (perturb-b FLOOR_C and TAU_C). Both are optional; with
neither supplied the module's behaviour is that of the frozen control-a scorer. The applied values
are recorded in the output JSON under "thresholds" (and in "exact_floor_relative_mse"/"tau_detect").

--thresholds takes a srcontrol.perturb_b_target_error (or srcontrol.perturb_target_error)
target_error.json and applies its FLOOR_L and TAU_L per (sample, equation) instead of as scalars
(FLOOR_L and TAU_L are not reduced to a scalar). It is mutually exclusive with --selection-floor and --tau. With --selection-rule
relative (which requires --thresholds and --k) the selection floor of a pair is
max(1e-20, k * L_dep) instead of FLOOR_L, L_dep = mean((y - f_dep(X))^2) / var(y) being the
relative loss of the deposited form on that pair; TAU_L is unchanged, so k changes the selection
only. FLOOR_L = max(1e-20, 4 L_dep), so --selection-rule relative --k 4 reproduces
--selection-rule floor wherever FLOOR_L is not clamped at 1e-20. The per-pair values applied are
recorded per equation under "thresholds_applied" and summarized in the output JSON's "thresholds"
block; in per-pair mode "exact_floor_relative_mse" and "tau_detect" are null, because no scalar is
applied.

--thresholds-key-by-seed (default off) changes only which entry of the --thresholds file is found
for a pair: the entries are resolved by the sample's root seed, read from the "seed" field of the
sample's meta.json, instead of by the resolved sample directory path. It lets one thresholds file
computed on one set of sample directories (the updated control) be applied to a sample drawn from
the same root seed in another directory (an axis level).
Without it the module keys entries by resolved sample directory path exactly as before. It needs
--thresholds. It fails, naming the equation, when a sample's seed cannot be read, and it fails when
two samples of the thresholds file, or two samples of the scored pools, carry the same root seed.
The threshold values, the selection rule, k, the output step and the false-positive check are not
touched by it. When it is used, the output JSON records the keying under "thresholds"."keying"; the
absence of that field means the entries were resolved by sample directory path.

--models <model_id ...> (perturb-c, additive) replaces the default stratum A model list
([m for m in data/models.json models if m["stratum"] == "A"]) by the named data/models.json entries,
in data/models.json order; an unknown id is an error. It changes nothing else (selection rule,
output step, scoring, false-positive check, thresholds handling, --thresholds-key-by-seed): only
which models' equations are scored, and the denominators reported in "counts_note" and in the text
summary's counts header, which state the overall/mass_action/saturating equation counts of the
listed models instead of the fixed 38/22/16. With --models absent the behaviour and the output are
byte-for-byte unchanged: the default model list is the same stratum A list as before, so the
computed denominators are 38/22/16 and no new key is added to the output JSON. When given, the
model list and its per-class equation counts are recorded under "models" in the output JSON.

Each --pool lists the restarts of one sample in restart order; the restart index of a run is its
position in its --pool list. Per pool and per stratum A equation:
  (1) Pooled front: srcontrol.pool.pooled_front over the member runs' stored hall_of_fame rows
      (hof/<model_id>__<variable>.json), members in restart order.
  (2) Selection: srcontrol.score.select_exact_floor on the pooled front, with the stored, unpruned
      pooled losses and var(y) of the shared sample (srcontrol.score.target_variance).
  (3) Output step on the selected row only: the srcontrol.gap_report.prune_negligible loop (greedy
      removal of additive operands of the PySR tree while the prediction changes by less than
      TAU_DETECT = 1.49e-8 relative RMS, cumulative against the unpruned tree), recording the
      removed operands; then canonical-form truncation of the pruned expression (terms with
      contribution < TAU_DETECT removed, coefficients kept; srcontrol.gap_report._truncate logic).
      Failure handling: if pruning raises, the tree stays unpruned; if truncation raises, the output
      is the pruned expression; if the pruned expression does not convert, the output is the
      selected expression.
  (1)-(3) read only the front, the candidate, the variable mapping and the sample (X, y), never
  deposited_rhs.
  (4) Verdicts (read deposited_rhs): 'with' = srcontrol.recovery.recovered(output, deposited_rhs),
      the unchanged README scorer; 'without' = srcontrol.score.score_equation
      on the selected row.
  False-positive check (reads deposited_rhs): for every equation counted with the output step, the
  relative RMS ||f_out - f_dep|| / ||f_dep|| on the sample, flagged above TAU_DETECT.

An equation for which no member has a hall-of-fame file, or whose pooled front is empty, counts as
not recovered with the error stored; members without a file are listed per equation.

Input checks (exit non-zero on failure): data/verify_manifest.py passes and every run's fit
manifest_hash equals its manifest_hash (srcontrol.pool.load_run); every run has fit status
complete; within a pool all runs share one sample (directory and seed) and have distinct
random_states; across pools the samples (directories and seeds) are distinct; all runs have the same
config sha256_file.

Output: <out>/pooled_score.json and <out>/summary.txt. Counts overall/mass_action/saturating without
and with the output step per pool, and their minimum over the pools (each column independently). This module imports neither pysr nor roadrunner (asserted).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import sympy

from srcontrol.gap_report import (TAU_DETECT, _const, _term_contributions, _truncate,
                                  prune_negligible, tree_eval)
from srcontrol.pool import _resolve_out, load_front, load_run, pooled_front
from srcontrol.recovery import (MODELS_PATH, REPO_ROOT, VERIFY_MANIFEST, parse, recovered,
                                skeleton, symbol_table)
from srcontrol.score import (CLASSES, EXACT_FLOOR_REL_MSE, _clean, _rel, score_equation,
                             select_exact_floor, select_pysr_best, target_variance, to_sympy)

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

JSON_NAME = "pooled_score.json"
SUMMARY_NAME = "summary.txt"
RULE_TEXT = {
    "pooling": ("srcontrol.pool.pooled_front over the member runs' stored hall_of_fame rows per "
                "(sample, equation), members in restart order (order within --pool)"),
    "selection": ("srcontrol.score.select_exact_floor on the pooled front: lowest complexity among "
                  "rows with stored, unpruned pooled loss / var(y) <= 1e-20 (ties to lower loss), "
                  "var(y) the population variance of the fitted target over all rows of the shared "
                  "sample; the pysr_best row of the pooled front if no row qualifies"),
    "output_step": ("on the selected row only: srcontrol.gap_report.prune_negligible (TAU_DETECT "
                    "relative RMS, cumulative against the unpruned tree), then canonical-form "
                    "truncation of terms with contribution < TAU_DETECT (coefficients kept); if "
                    "pruning raises the tree stays unpruned, if truncation raises the output is "
                    "the pruned expression, if the pruned expression does not convert the output "
                    "is the selected expression; reads the candidate, the variable mapping and the "
                    "sample only, never deposited_rhs"),
    "verdict_with": "srcontrol.recovery.recovered(output, deposited_rhs), the unchanged README scorer",
    "verdict_without": "srcontrol.score.score_equation (rule exact_floor) on the selected row",
    "false_positive_check": ("for equations counted with the output step: relative RMS of the "
                             "output against deposited_rhs on the sample, flagged above TAU_DETECT"),
}


def rule_text(floor: float, tau: float, per_pair: "PerPairThresholds | None" = None) -> dict:
    """RULE_TEXT with the applied thresholds substituted; RULE_TEXT unchanged at the defaults."""
    if per_pair is not None:
        return {k: v.replace("1e-20", per_pair.floor_text).replace("TAU_DETECT", "TAU_L")
                for k, v in RULE_TEXT.items()}
    if floor == EXACT_FLOOR_REL_MSE and tau == TAU_DETECT:
        return dict(RULE_TEXT)
    return {k: v.replace("1e-20", repr(floor)).replace("TAU_DETECT", f"tau {tau!r}")
            for k, v in RULE_TEXT.items()}


def verify_manifest() -> dict:
    proc = subprocess.run([sys.executable, "-B", str(VERIFY_MANIFEST)],
                          cwd=REPO_ROOT, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    m = re.search(r"manifest_hash ([0-9a-f]{64})", proc.stdout)
    if proc.returncode != 0 or not m:
        raise SystemExit(f"data/verify_manifest.py exited {proc.returncode}: {out}")
    return {"exit_code": proc.returncode, "output": out, "manifest_hash": m.group(1)}


def named(text: str, vn: dict) -> str:
    return re.sub(r"\bx\d+\b", lambda m: vn.get(m.group(0), m.group(0)), text)


# ---------------------------------------------------------------------------------------------
# Per (sample, equation) thresholds
# ---------------------------------------------------------------------------------------------


def sample_seed_from_meta(sample_dir: Path) -> int:
    """The root seed of a sample, read from the "seed" field of <sample_dir>/meta.json. Raises
    ValueError, naming the file, when the file or the field is missing or not an integer."""
    meta_path = Path(sample_dir) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as exc:
        raise ValueError(f"cannot read {meta_path}: {exc!r}")
    if not isinstance(meta, dict) or "seed" not in meta:
        raise ValueError(f"{meta_path} has no 'seed' field")
    seed = meta["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{meta_path}: seed {seed!r} is not an integer")
    return int(seed)


class PerPairThresholds:
    """FLOOR_L and TAU_L per (sample, equation) from a target_error.json, applied without a scalar
    reduction. With rule "relative" the selection floor of a pair is max(1e-20, k * L_dep) and
    TAU_L is unchanged; with rule "floor" it is the file's own FLOOR_L.

    key_by_seed selects how an entry is found and nothing else: False (the default) keys entries by
    resolved sample directory path, True by the sample's root seed read from its meta.json."""

    def __init__(self, path: Path, rule: str = "floor", k: float | None = None,
                 key_by_seed: bool = False):
        self.path = Path(path)
        self.rule = rule
        self.k = k
        self.key_by_seed = bool(key_by_seed)
        self.keying = ("sample root seed from meta.json" if self.key_by_seed
                       else "resolved sample directory path")
        self.sample_seeds: dict[str, int] = {}
        self._seed_of_dir: dict[str, int] = {}
        self._lookup_dir_of_seed: dict[int, str] = {}
        doc = json.loads(self.path.read_text())
        self.manifest_hash = doc.get("manifest_hash")
        self.level_dir = doc.get("level_dir")
        self.definition = doc.get("definition")
        self.rule_definitions = doc.get("rule")
        self.pairs: dict[tuple, dict] = {}
        seed_of_sample_key: dict[int, str] = {}
        for sample_key, sample in doc["samples"].items():
            sample_dir = REPO_ROOT / sample_key
            key_path = str(sample_dir.resolve())
            sample_key_part = key_path
            if self.key_by_seed:
                try:
                    seed = sample_seed_from_meta(sample_dir)
                except ValueError as exc:
                    raise SystemExit(f"{_rel(self.path)}: sample {sample_key}: {exc}")
                declared = sample.get("seed")
                if declared is not None and int(declared) != seed:
                    raise SystemExit(f"{_rel(self.path)}: sample {sample_key}: recorded seed "
                                     f"{declared} differs from meta.json seed {seed}")
                if seed in seed_of_sample_key:
                    raise SystemExit(f"{_rel(self.path)}: samples {seed_of_sample_key[seed]} and "
                                     f"{sample_key} carry the same root seed {seed}; entries "
                                     f"cannot be resolved by seed (--thresholds-key-by-seed)")
                seed_of_sample_key[seed] = sample_key
                self.sample_seeds[sample_key] = seed
                self._seed_of_dir[key_path] = seed
                sample_key_part = seed
            for row in sample["equations"]:
                self.pairs[(sample_key_part, row["model_id"], row["variable"])] = row
        if rule == "relative":
            if k is None or not (k > 0):
                raise SystemExit("selection rule 'relative' needs a positive k")
            self.floor_text = (f"max(1e-20, k L_dep) per (sample, equation) with k = {k!r} "
                               f"(L_dep from {_rel(self.path)})")
        elif rule == "floor":
            self.floor_text = f"FLOOR_L per (sample, equation) from {_rel(self.path)}"
        else:
            raise SystemExit(f"unknown selection rule {rule!r}")

    def _lookup_seed(self, sample_dir: Path, resolved: str, model_id: str, variable: str) -> int:
        """The root seed of a scored sample, from its meta.json; cached per resolved directory."""
        seed = self._seed_of_dir.get(resolved)
        if seed is None:
            try:
                seed = sample_seed_from_meta(Path(sample_dir))
            except ValueError as exc:
                raise SystemExit(f"{_rel(self.path)}: equation {model_id}:{variable}: {exc}")
            self._seed_of_dir[resolved] = seed
        other = self._lookup_dir_of_seed.setdefault(seed, resolved)
        if other != resolved:
            raise SystemExit(f"{_rel(self.path)}: equation {model_id}:{variable}: scored samples "
                             f"{other} and {resolved} carry the same root seed {seed}; entries "
                             f"cannot be resolved by seed (--thresholds-key-by-seed)")
        return seed

    def for_pair(self, sample_dir: Path, model_id: str, variable: str) -> dict:
        resolved = str(Path(sample_dir).resolve())
        if self.key_by_seed:
            seed = self._lookup_seed(sample_dir, resolved, model_id, variable)
            key, where = (seed, model_id, variable), f"root seed {seed} (sample {resolved})"
        else:
            key, where = (resolved, model_id, variable), f"sample {resolved}"
        row = self.pairs.get(key)
        if row is None:
            raise SystemExit(f"{_rel(self.path)}: no entry for {where}, equation "
                             f"{model_id}:{variable}")
        floor_l, tau_l = float(row["FLOOR_L"]), float(row["TAU_L"])
        if self.rule == "relative":
            floor = max(EXACT_FLOOR_REL_MSE, float(self.k) * float(row["L_dep"]))
        else:
            floor = floor_l
        return {"selection_floor_rel_mse": floor, "tau": tau_l, "rule": self.rule, "k": self.k,
                "FLOOR_L": floor_l, "TAU_L": tau_l, "e": float(row["e"]),
                "L_dep": float(row["L_dep"]),
                "target_variance_thresholds_file": float(row["target_variance"])}

    def stats(self, applied: list[dict]) -> dict:
        def q(vals):
            v = sorted(float(x) for x in vals)
            if not v:
                return None
            return {"n": len(v), "min": v[0], "median": float(np.median(v)), "max": v[-1]}
        return {"selection_floor_rel_mse": q([a["selection_floor_rel_mse"] for a in applied]),
                "tau": q([a["tau"] for a in applied]),
                "FLOOR_L": q([a["FLOOR_L"] for a in applied]),
                "TAU_L": q([a["TAU_L"] for a in applied]),
                "e": q([a["e"] for a in applied]),
                "L_dep": q([a["L_dep"] for a in applied])}


# ---------------------------------------------------------------------------------------------
# Output step (reads the candidate expression, the variable mapping and the sample only)
# ---------------------------------------------------------------------------------------------


def _removals_labeled(node) -> list:
    """srcontrol.gap_report._removals with the removed operand attached; same candidate order."""
    out = []
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            out += [(node.right, ("+", node.left)), (node.left, ("+", node.right))]
        elif isinstance(node.op, ast.Sub):
            out += [(node.left, ("-", node.right)),
                    (ast.UnaryOp(op=ast.USub(), operand=node.right), ("+", node.left))]
        out += [(ast.BinOp(left=v, op=node.op, right=node.right), r)
                for v, r in _removals_labeled(node.left)]
        out += [(ast.BinOp(left=node.left, op=node.op, right=v), r)
                for v, r in _removals_labeled(node.right)]
    elif isinstance(node, ast.UnaryOp) and _const(node) is None:
        out += [(ast.UnaryOp(op=node.op, operand=v), r) for v, r in _removals_labeled(node.operand)]
    return out


def prune_labeled(equation: str, env: dict, y: np.ndarray,
                  tau: float = TAU_DETECT) -> tuple[str, float, list]:
    """Same greedy loop as srcontrol.gap_report.prune_negligible, recording removed operands."""
    y_norm = float(np.linalg.norm(y))
    tree = ast.parse(equation, mode="eval").body
    base = tree_eval(equation, env)
    change, removed = 0.0, []
    while True:
        best = None
        for cand, rem in _removals_labeled(tree):
            d = float(np.linalg.norm(tree_eval(ast.unparse(cand), env) - base)) / y_norm
            if d < tau and (best is None or d < best[1]):
                best = (cand, d, rem)
        if best is None:
            return ast.unparse(tree), change, removed
        tree, change = best[0], best[1]
        removed.append({"sign": best[2][0], "operand": ast.unparse(best[2][1]),
                        "cumulative_change_rel_rms": change})


def truncate_expr(sk, species, X, y, tau: float = TAU_DETECT):
    """srcontrol.gap_report._truncate logic, returning the truncated expression (coefficients kept)
    and the dropped terms with their contributions."""
    form = sk.form
    contrib = _term_contributions(form, species, X, y)
    n = len(form.numerator)
    keep_num = [t for t, c in zip(form.numerator, contrib[:n]) if not (c < tau)]
    keep_den = [t for t, c in zip(form.denominator[1:], contrib[n:]) if not (c < tau)]
    dropped = ([{"term": sympy.sstr(t.remainder), "part": "numerator", "contribution": c}
                for t, c in zip(form.numerator, contrib[:n]) if c < tau]
               + [{"term": sympy.sstr(t.remainder), "part": "denominator", "contribution": c}
                  for t, c in zip(form.denominator[1:], contrib[n:]) if c < tau])
    num = sympy.Add(*[t.coefficient * t.remainder for t in keep_num])
    den = form.denominator[0].remainder + sympy.Add(*[t.coefficient * t.remainder
                                                      for t in keep_den])
    return num / den, dropped


def output_step(equation: str, vn: dict, species: list, X: np.ndarray, y: np.ndarray,
                tau: float = TAU_DETECT) -> dict:
    env = {x: X[:, species.index(s)] for x, s in vn.items()}
    res = {"errors": []}
    try:
        pruned, change, removed = prune_labeled(equation, env, y, tau)
        ref_text, ref_change = prune_negligible(equation, env, y, tau)
        res["check_prune_equals_gap_report"] = (pruned == ref_text and change == ref_change)
    except Exception as exc:
        pruned, change, removed = equation, 0.0, []
        res["errors"].append(f"prune: {exc!r}")
        res["check_prune_equals_gap_report"] = None
    res.update({"pruned_equation": pruned, "pruned_named": named(pruned, vn),
                "prune_change_rel_rms": change,
                "pruned_operands": [dict(r, operand=named(r["operand"], vn)) for r in removed]})
    try:
        base_expr = to_sympy(pruned, vn)
    except Exception as exc:
        res["errors"].append(f"conversion of pruned expression: {exc!r}")
        try:
            base_expr = to_sympy(equation, vn)
        except Exception as exc2:
            res["errors"].append(f"conversion of selected expression: {exc2!r}")
            base_expr = None
    out_expr, dropped = base_expr, []
    if base_expr is None:
        res["check_truncate_equals_gap_report"] = None
    else:
        try:
            sk = skeleton(base_expr, species)
            out_expr, dropped = truncate_expr(sk, species, X, y, tau)
            ref_trunc, _, _ = _truncate(sk, species, X, y, tau)
            res["check_truncate_equals_gap_report"] = skeleton(out_expr, species).text == ref_trunc
        except Exception as exc:
            res["errors"].append(f"truncation: {exc!r}")
            out_expr, dropped = base_expr, []
            res["check_truncate_equals_gap_report"] = None
    res["truncated_terms"] = dropped
    res["modified"] = bool(removed) or bool(dropped)
    res["output_expr_obj"] = out_expr
    res["output_expression"] = None if out_expr is None else sympy.sstr(out_expr)
    return res


# ---------------------------------------------------------------------------------------------
# Runs, pools, equations
# ---------------------------------------------------------------------------------------------


def run_info(path: str, manifest_hash: str) -> dict:
    run = Path(path)
    info = load_run(run, manifest_hash)
    meta = json.loads((run / "run_meta.json").read_text())
    info["config_sha256_file"] = meta["config"].get("sha256_file")
    info["fit_errors"] = list(meta.get("errors", []))
    return info


def check_inputs(pools: list[list[dict]]) -> list[str]:
    problems = []
    for p, runs in enumerate(pools, 1):
        for r in runs:
            if r["fit_status"] != "complete":
                problems.append(f"pool {p}: {r['run']}: fit status {r['fit_status']}")
            if r["config_sha256_file"] is None:
                problems.append(f"pool {p}: {r['run']}: no config sha256_file in run_meta.json")
        seeds = sorted({r["sample_seed"] for r in runs})
        dirs = sorted({str(r["sample_dir"].resolve()) for r in runs})
        if len(seeds) != 1 or len(dirs) != 1:
            problems.append(f"pool {p}: runs do not share one sample: seeds {seeds}, "
                            f"directories {dirs}")
        states = [r["random_state"] for r in runs]
        if len(set(states)) != len(states):
            problems.append(f"pool {p}: random_states not distinct: {states}")
    for a in range(len(pools)):
        for b in range(a + 1, len(pools)):
            ra, rb = pools[a][0], pools[b][0]
            if ra["sample_seed"] == rb["sample_seed"] or \
                    ra["sample_dir"].resolve() == rb["sample_dir"].resolve():
                problems.append(f"pools {a + 1} and {b + 1} share a sample: "
                                f"{ra['sample_path']} (seed {ra['sample_seed']}), "
                                f"{rb['sample_path']} (seed {rb['sample_seed']})")
    shas = sorted({r["config_sha256_file"] for runs in pools for r in runs}, key=str)
    if len(shas) != 1:
        problems.append(f"config sha256_file differs across runs: {shas}")
    return problems


def load_sample(sample_dir: Path, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """(X of shape (R*M, S), dXdt of shape (R*M, S)) as srcontrol.fit builds them."""
    species = list(model["dynamic_species"])
    data = np.load(sample_dir / f"{model['model_id']}.npz")
    if [str(s) for s in data["species"]] != species:
        raise SystemExit(f"{sample_dir}/{model['model_id']}.npz: species differ from "
                         f"dynamic_species {species}")
    Xa = np.asarray(data["X"], dtype=float)
    R, M, S = Xa.shape
    return Xa.reshape(R * M, S), np.asarray(data["dXdt"], dtype=float).reshape(R * M, S)


def select_models(model_ids: "list[str] | None") -> list[dict]:
    """The stratum A models (model_ids is None, the default) or the named data/models.json models,
    in data/models.json order (--models, perturb-c, additive). Raises SystemExit naming any id in
    model_ids that is not a data/models.json model_id."""
    all_models = json.loads(MODELS_PATH.read_text())["models"]
    if model_ids is None:
        return [m for m in all_models if m["stratum"] == "A"]
    known = {m["model_id"] for m in all_models}
    unknown = [i for i in model_ids if i not in known]
    if unknown:
        raise SystemExit(f"--models: unknown model id(s): {unknown}")
    wanted = set(model_ids)
    return [m for m in all_models if m["model_id"] in wanted]


def model_equation_counts(models: list[dict]) -> dict:
    """overall/mass_action/saturating equation counts of `models` (the --models denominators)."""
    eqs = [eq for m in models for eq in m["equations"]]
    return {"overall": len(eqs),
            **{cl: sum(eq["kinetic_class"] == cl for eq in eqs) for cl in CLASSES}}


def counts(rows: list, key) -> dict:
    return {"overall": sum(bool(key(r)) for r in rows),
            **{cl: sum(bool(key(r)) for r in rows if r["kinetic_class"] == cl) for cl in CLASSES}}


def minimum(cs: list) -> dict:
    return {k: min(c[k] for c in cs) for k in ("overall", *CLASSES)}


def select_floor(front: list[dict], var_y: float,
                 floor: float = EXACT_FLOOR_REL_MSE) -> tuple[int, str]:
    """srcontrol.score.select_exact_floor with the relative-loss floor as a parameter; at the
    default floor it delegates to that function."""
    if floor == EXACT_FLOOR_REL_MSE:
        return select_exact_floor(front, var_y)
    threshold = floor * var_y
    eligible = [i for i, r in enumerate(front) if float(r["loss"]) <= threshold]
    if eligible:
        return min(eligible,
                   key=lambda i: (int(front[i]["complexity"]), float(front[i]["loss"]), i)), "floor"
    return select_pysr_best(front), "pysr_best_fallback"


def score_selected(front: list[dict], i: int, branch: str, vn: dict, species: list, deposited: str,
                   var_y: float, floor: float) -> dict:
    """srcontrol.score.score_equation (rule exact_floor) on the row selected with `floor`; at the
    default floor score_equation itself is used, so its output is unchanged."""
    if floor == EXACT_FLOOR_REL_MSE:
        out = score_equation(front, vn, species, deposited, "exact_floor", var_y)
        if out["selected_index"] != i:
            raise SystemExit(f"score_equation selected {out['selected_index']}, "
                             f"select_floor {i}")
        return out
    row = front[i]
    loss = float(row["loss"])
    out = {"selected_index": i, "complexity": int(row["complexity"]), "loss": loss,
           "equation": row["equation"], "expression": None, "candidate_skeleton": None,
           "deposited_skeleton": None, "verdict": False, "coefficient_error": None, "error": None,
           "branch": branch, "relative_mse": loss / var_y if var_y > 0 else None,
           "n_rows_at_floor": sum(float(r["loss"]) <= floor * var_y for r in front)}
    try:
        expr = to_sympy(row["equation"], vn)
        out["expression"] = sympy.sstr(expr)
    except Exception as exc:
        out["error"] = f"conversion: {exc!r}"
        return out
    try:
        rec = recovered(expr, deposited, species)
    except Exception as exc:
        out["error"] = f"scoring: {exc!r}"
        return out
    err = rec.coefficient_error
    out.update({"candidate_skeleton": rec.candidate.text, "deposited_skeleton": rec.deposited.text,
                "verdict": bool(rec.recovered),
                "coefficient_error": None if err is None else {
                    "relative": list(err.relative), "max": err.max, "median": err.median}})
    return out


def score_equation_pooled(runs: list[dict], model: dict, eq: dict, sample_dir: Path,
                          X: np.ndarray, dXdt: np.ndarray,
                          floor: float = EXACT_FLOOR_REL_MSE, tau: float = TAU_DETECT,
                          per_pair: PerPairThresholds | None = None) -> dict:
    species = list(model["dynamic_species"])
    var = eq["variable"]
    applied = None
    if per_pair is not None:
        applied = per_pair.for_pair(sample_dir, model["model_id"], var)
        floor, tau = applied["selection_floor_rel_mse"], applied["tau"]
    restart_of = {r["run"]: i for i, r in enumerate(runs)}
    var_y, n_rows = target_variance(sample_dir, model, var)
    fronts, vns, missing = [], [], []
    for r in runs:
        hof = load_front(r, model, var, n_rows)
        if hof is None:
            missing.append(r["run"])
            continue
        fronts.append((r["run"], hof["front"]))
        vns.append(hof["variable_names"])
    if any(v != vns[0] for v in vns):
        raise SystemExit(f"{model['model_id']}:{var}: member variable-name mappings differ: {vns}")
    pooled = pooled_front(fronts)
    entry = {"model_id": model["model_id"], "variable": var,
             "kinetic_class": eq["kinetic_class"],
             **({"thresholds_applied": applied} if applied is not None else {}),
             "target_variance": var_y, "target_rows": n_rows,
             "member_front_sizes": {r: len(f) for r, f in fronts},
             "members_without_hof": missing,
             "pooled_front_size": len(pooled)}
    if not pooled:
        err = "no hall of fame file in any member" if not fronts else "empty pooled front"
        entry.update({"selected": None,
                      "without": {"verdict": False, "candidate_skeleton": None,
                                  "deposited_skeleton": None, "error": err},
                      "output_step": None,
                      "with": {"verdict": False, "output_skeleton": None,
                               "deposited_skeleton": None, "error": err},
                      "false_positive_check": None})
        return entry
    vn = vns[0]
    y = dXdt[:, species.index(var)]

    # (2) selection: pooled front and var(y) only
    i, branch = select_floor(pooled, var_y, floor)
    row = pooled[i]
    # (3) output step: candidate, variable mapping and sample only
    step = output_step(row["equation"], vn, species, X, y, tau)

    # ---- (4) verdicts and false-positive check: the only reads of deposited_rhs ----
    dep = eq["deposited_rhs"]
    try:
        before = score_selected(pooled, i, branch, vn, species, dep, var_y, floor)
    except SystemExit as exc:
        raise SystemExit(f"{model['model_id']}:{var}: {exc}")
    if step["output_expr_obj"] is None:
        after = {"verdict": False, "output_skeleton": None, "deposited_skeleton": None,
                 "error": "no output expression (see output_step errors)"}
    else:
        try:
            rec = recovered(step["output_expr_obj"], dep, species)
            after = {"verdict": bool(rec.recovered), "output_skeleton": rec.candidate.text,
                     "deposited_skeleton": rec.deposited.text, "error": None}
        except Exception as exc:
            after = {"verdict": False, "output_skeleton": None, "deposited_skeleton": None,
                     "error": f"scoring: {exc!r}"}
    fp = None
    if after["verdict"]:
        try:
            syms = [symbol_table(species)[s] for s in species]
            f_dep = sympy.lambdify(syms, parse(dep, species), modules="numpy")
            f_out = sympy.lambdify(syms, step["output_expr_obj"], modules="numpy")
            with np.errstate(all="ignore"):
                y_dep = np.broadcast_to(np.asarray(f_dep(*X.T), dtype=float), y.shape)
                y_out = np.broadcast_to(np.asarray(f_out(*X.T), dtype=float), y.shape)
            rr = float(np.linalg.norm(y_out - y_dep) / np.linalg.norm(y_dep))
            fp = {"rel_rms_output_vs_deposited": rr, "above_tau_detect": not (rr <= tau),
                  "error": None}
        except Exception as exc:
            fp = {"rel_rms_output_vs_deposited": None, "above_tau_detect": None,
                  "error": repr(exc)}
    entry.update({
        "selected": {"pooled_index": i, "source_run": row["source_run"],
                     "source_restart": restart_of[row["source_run"]],
                     "source_index": row["source_index"],
                     "complexity": row["complexity"], "loss": row["loss"],
                     "L": row["loss"] / var_y if var_y > 0 else None,
                     "branch": branch, "equation": row["equation"],
                     "equation_named": named(row["equation"], vn)},
        "without": {"verdict": bool(before["verdict"]),
                    "candidate_skeleton": before.get("candidate_skeleton"),
                    "deposited_skeleton": before.get("deposited_skeleton"),
                    "error": before.get("error")},
        "output_step": {k: v for k, v in step.items() if k != "output_expr_obj"},
        "with": after,
        "false_positive_check": fp,
    })
    return entry


def score_pool(runs: list[dict], models: list[dict], floor: float = EXACT_FLOOR_REL_MSE,
               tau: float = TAU_DETECT, per_pair: PerPairThresholds | None = None) -> dict:
    sample_dir = runs[0]["sample_dir"]
    eqs = []
    for model in models:
        X, dXdt = load_sample(sample_dir, model)
        for eq in model["equations"]:
            eqs.append(score_equation_pooled(runs, model, eq, sample_dir, X, dXdt, floor, tau,
                                             per_pair))
    tag = lambda e: f"{e['model_id']}:{e['variable']}"  # noqa: E731
    errors = []
    for e in eqs:
        o = e["output_step"] or {}
        for msg in (o.get("errors") or []):
            errors.append(f"{tag(e)}: output step: {msg}")
        for side in ("without", "with"):
            if e[side].get("error"):
                errors.append(f"{tag(e)}: {side}: {e[side]['error']}")
        if e["false_positive_check"] and e["false_positive_check"].get("error"):
            errors.append(f"{tag(e)}: false-positive check: {e['false_positive_check']['error']}")
    per_pair_block = ({} if per_pair is None else
                      {"thresholds_per_pair": {
                          "mode": "per (sample, equation)",
                          "selection_rule": per_pair.rule,
                          "k": per_pair.k,
                          "thresholds_json": _rel(per_pair.path),
                          "n_pairs": len(eqs),
                          "statistics": per_pair.stats([e["thresholds_applied"] for e in eqs]),
                      }})
    return {
        "pool": f"s{runs[0]['sample_seed']}",
        "sample_seed": runs[0]["sample_seed"],
        "sample_path": runs[0]["sample_path"],
        **per_pair_block,
        "members": [{"run": r["run"], "restart": i, "random_state": r["random_state"],
                     "sample_seed": r["sample_seed"], "sample_path": r["sample_path"],
                     "config": r["config"], "config_sha256_file": r["config_sha256_file"],
                     "fit_status": r["fit_status"], "fit_manifest_hash": r["fit_manifest_hash"],
                     "fit_errors": r["fit_errors"]} for i, r in enumerate(runs)],
        "random_states": [r["random_state"] for r in runs],
        "totals": {"overall": len(eqs),
                   **{c: sum(e["kinetic_class"] == c for e in eqs) for c in CLASSES}},
        "counts_without": counts(eqs, lambda e: e["without"]["verdict"]),
        "counts_with": counts(eqs, lambda e: e["with"]["verdict"]),
        "exact_floor_branches": {b: sum((e["selected"] or {}).get("branch") == b for e in eqs)
                                 for b in ("floor", "pysr_best_fallback")},
        "n_outputs_modified": sum(bool((e["output_step"] or {}).get("modified")) for e in eqs),
        "gained_by_output_step": [tag(e) for e in eqs
                                  if e["with"]["verdict"] and not e["without"]["verdict"]],
        "lost_by_output_step": [tag(e) for e in eqs
                                if e["without"]["verdict"] and not e["with"]["verdict"]],
        "false_positive_flagged": [tag(e) for e in eqs if e["false_positive_check"]
                                   and e["false_positive_check"]["above_tau_detect"] is not False],
        "check_prune_differences": [tag(e) for e in eqs if e["output_step"]
                                    and e["output_step"]["check_prune_equals_gap_report"] is False],
        "check_truncate_differences": [tag(e) for e in eqs if e["output_step"] and
                                       e["output_step"]["check_truncate_equals_gap_report"] is False],
        "errors": errors,
        "equations": eqs,
    }


# ---------------------------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------------------------


def fmt(c: dict) -> str:
    return f"{c['overall']}/{c['mass_action']}/{c['saturating']}"


def _g(v) -> str:
    return "-" if v is None else f"{v:.3e}"


def _threshold_lines(s: dict) -> list:
    """The threshold line(s) of the text summary; unchanged wording in scalar mode."""
    t = s["thresholds"]
    if t.get("mode") != "per (sample, equation)":
        return [f"  TAU_DETECT {s['tau_detect']}; exact_floor threshold loss/var(y) <= "
                f"{s['exact_floor_relative_mse']}"]
    st = t["statistics"]
    fmt_q = lambda q: ("-" if q is None else  # noqa: E731
                       f"n {q['n']} min {q['min']:.3e} median {q['median']:.3e} "
                       f"max {q['max']:.3e}")
    return [
        f"  thresholds per (sample, equation) from {t['thresholds_json']}; selection rule "
        f"{t['selection_rule']}" + ("" if t["k"] is None else f", k {t['k']!r}"),
        f"    selection floor loss/var(y) <= {t['selection_floor_definition']}",
        f"    selection floor applied: {fmt_q(st['selection_floor_rel_mse'])}",
        f"    tau (output step, false-positive check) = TAU_L: {fmt_q(st['tau'])}",
        f"    e: {fmt_q(st['e'])}; L_dep: {fmt_q(st['L_dep'])}",
        f"    {t['no_scalar_reduction']}",
    ]


def text_summary(s: dict, denom: dict) -> str:
    L = [
        "srcontrol.pooled_score: pooled restarts, exact_floor selection, output step",
        "",
        f"command: {s['command']}",
        f"data/verify_manifest.py: exit {s['verify_manifest']['exit_code']}; "
        f"{s['verify_manifest']['output']}",
        f"manifest_hash {s['manifest_hash']}; every run's fit manifest_hash equal (checked)",
        f"config {s['config']['name']}: sha256_file {s['config']['sha256_file']} (equal for all "
        f"{s['n_runs']} runs; checked); sha256_canonical_json "
        f"{s['config']['sha256_canonical_json']}",
        "",
        "Rule:",
        *(f"  {k}: {v}" for k, v in s["rule"].items()),
        *_threshold_lines(s),
        "",
        "== Members per pool (restart index = position in --pool; random_state, sample seed) ==",
    ]
    for p in s["pools"]:
        L.append(f"pool {p['pool']} (sample {p['sample_path']}, seed {p['sample_seed']}):")
        for m in p["members"]:
            L.append(f"  restart {m['restart']}: {m['run']} (random_state {m['random_state']}, "
                     f"sample seed {m['sample_seed']}, fit status {m['fit_status']}, fit errors "
                     f"{len(m['fit_errors'])})")
    L += ["", "== Counts overall/mass_action/saturating (out of "
          f"{denom['overall']}/{denom['mass_action']}/{denom['saturating']}) ==",
          f"{'pool':<10} {'without output step':<22} {'with output step':<22} "
          "floor/fallback  modified"]
    for p in s["pools"]:
        b = p["exact_floor_branches"]
        L.append(f"{p['pool']:<10} {fmt(p['counts_without']):<22} {fmt(p['counts_with']):<22} "
                 f"{b['floor']}/{b['pysr_best_fallback']:<13} {p['n_outputs_modified']}")
    mo = s["minimum_over_pools"]
    L.append(f"{'minimum':<10} {fmt(mo['without']):<22} {fmt(mo['with']):<22} "
             "(each column independently)")
    L += ["", "== Changed equations: verdict without != verdict with the output step =="]
    for p in s["pools"]:
        for e in p["equations"]:
            if e["without"]["verdict"] == e["with"]["verdict"]:
                continue
            sel, o = e["selected"], e["output_step"]
            pruned = "; ".join(f"{x['sign']}({x['operand']})" for x in o["pruned_operands"]) \
                or "none"
            trunc = "; ".join(f"{x['term']} [{x['part']}, {x['contribution']:.2e}]"
                              for x in o["truncated_terms"]) or "none"
            L.append(f"  {p['pool']} {e['model_id']}:{e['variable']} ({e['kinetic_class']}): "
                     f"row restart {sel['source_restart']} index {sel['source_index']} "
                     f"c{sel['complexity']} L {_g(sel['L'])} {sel['branch']}; pruned operands: "
                     f"{pruned}; truncated: {trunc}; verdict {int(e['without']['verdict'])} -> "
                     f"{int(e['with']['verdict'])}")
            L.append(f"      output skeleton    {e['with']['output_skeleton']}")
            L.append(f"      deposited skeleton {e['without']['deposited_skeleton']}")
    L += ["", "== False-positive check (equations counted with the output step) =="]
    for p in s["pools"]:
        rows = [e for e in p["equations"] if e["with"]["verdict"]]
        vals = [e["false_positive_check"]["rel_rms_output_vs_deposited"] for e in rows
                if e["false_positive_check"]["rel_rms_output_vs_deposited"] is not None]
        L.append(f"  {p['pool']}: counted {len(rows)}; flagged {len(p['false_positive_flagged'])} "
                 f"{p['false_positive_flagged'] or ''}; max rel RMS "
                 f"{_g(max(vals) if vals else None)}")
    L += ["", "== Checks and errors =="]
    for p in s["pools"]:
        L.append(f"  {p['pool']}: labeled pruning differs from gap_report.prune_negligible: "
                 f"{len(p['check_prune_differences'])} {p['check_prune_differences'] or ''}; "
                 f"truncated skeleton differs from gap_report._truncate: "
                 f"{len(p['check_truncate_differences'])} {p['check_truncate_differences'] or ''}; "
                 f"errors {len(p['errors'])}")
        L += [f"    {x}" for x in p["errors"]]
    L += ["", f"Per-equation detail: {s['json']}"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.pooled_score", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", dest="pools", action="append", nargs="+", required=True,
                        metavar="RUN_DIR",
                        help="run directories (srcontrol.fit) of one sample, in restart order")
    parser.add_argument("--out", required=True, help="output directory under runs/")
    parser.add_argument("--selection-floor", type=float, default=None, metavar="FLOOR",
                        help="selection floor on relative loss (loss / var(y)) in place of "
                             f"EXACT_FLOOR_REL_MSE {EXACT_FLOOR_REL_MSE!r} (perturb-b FLOOR_C)")
    parser.add_argument("--tau", type=float, default=None, metavar="TAU",
                        help="output-step and false-positive threshold in place of TAU_DETECT "
                             f"{TAU_DETECT!r} (perturb-b TAU_C)")
    parser.add_argument("--thresholds", default=None, metavar="TARGET_ERROR_JSON",
                        help="target_error.json whose FLOOR_L and TAU_L are applied per (sample, "
                             "equation) instead of as scalars")
    parser.add_argument("--selection-rule", choices=("floor", "relative"), default="floor",
                        help="with --thresholds: 'floor' uses FLOOR_L; 'relative' uses "
                             "max(1e-20, k * L_dep) as the selection floor of the pair")
    parser.add_argument("--k", type=float, default=None, metavar="K",
                        help="factor of the target-error-relative selection rule (--selection-rule "
                             "relative)")
    parser.add_argument("--thresholds-key-by-seed", dest="thresholds_key_by_seed",
                        action="store_true", default=False,
                        help="with --thresholds: resolve each (sample, equation) entry by the "
                             "sample's root seed, read from the sample's meta.json, instead of by "
                             "the resolved sample directory path, so a thresholds file computed on "
                             "the control's sample directories applies to a level sample drawn "
                             "from the same root seed; default off (keying by sample directory "
                             "path). Changes no threshold value, the selection rule, k, the output "
                             "step or the false-positive check")
    parser.add_argument("--models", nargs="+", default=None, metavar="MODEL_ID",
                        help="data/models.json model ids to score in place of the default stratum "
                             "A list, in data/models.json order (perturb-c, additive); an unknown "
                             "id is an error. Changes only which models are scored and the reported "
                             "denominators (counts_note, text summary); with --models absent the "
                             "output is byte-for-byte unchanged")
    args = parser.parse_args(argv)
    for name in ("selection_floor", "tau", "k"):
        v = getattr(args, name)
        if v is not None and not (v > 0):
            parser.error(f"--{name.replace('_', '-')} must be positive, got {v}")
    if args.thresholds is not None and (args.selection_floor is not None or args.tau is not None):
        parser.error("--thresholds is mutually exclusive with --selection-floor and --tau")
    if args.selection_rule == "relative":
        if args.thresholds is None:
            parser.error("--selection-rule relative needs --thresholds")
        if args.k is None:
            parser.error("--selection-rule relative needs --k")
    elif args.k is not None:
        parser.error("--k applies only to --selection-rule relative")
    if args.thresholds_key_by_seed and args.thresholds is None:
        parser.error("--thresholds-key-by-seed needs --thresholds")
    floor = EXACT_FLOOR_REL_MSE if args.selection_floor is None else args.selection_floor
    tau = TAU_DETECT if args.tau is None else args.tau
    per_pair = None
    if args.thresholds is not None:
        tpath = Path(args.thresholds)
        tpath = (tpath if tpath.is_absolute() else Path.cwd() / tpath).resolve()
        if not tpath.is_file():
            parser.error(f"no such thresholds file: {args.thresholds}")
        per_pair = PerPairThresholds(tpath, args.selection_rule, args.k,
                                     args.thresholds_key_by_seed)
    for pool in args.pools:
        for r in pool:
            if not (Path(r) / "run_meta.json").is_file():
                parser.error(f"no run_meta.json in {r}")
    out = _resolve_out(args.out)
    t0 = time.time()

    vm = verify_manifest()
    mh = vm["manifest_hash"]
    print(vm["output"], flush=True)
    pools = [[run_info(r, mh) for r in pool] for pool in args.pools]
    problems = check_inputs(pools)
    if problems:
        raise SystemExit("input check failed:\n  " + "\n  ".join(problems))
    first = pools[0][0]
    models = select_models(args.models)
    denom = model_equation_counts(models)

    if per_pair is not None and per_pair.manifest_hash not in (None, mh):
        raise SystemExit(f"{_rel(per_pair.path)}: manifest_hash {per_pair.manifest_hash} differs "
                         f"from data/ {mh}")

    results = []
    for runs in pools:
        res = score_pool(runs, models, floor, tau, per_pair)
        results.append(res)
        print(f"pool {res['pool']}: without {fmt(res['counts_without'])} with "
              f"{fmt(res['counts_with'])} ({time.time() - t0:.0f} s)", flush=True)

    command = ["python -m srcontrol.pooled_score"]
    for pool in args.pools:
        command += ["--pool", *pool]
    command += ["--out", args.out]
    if args.selection_floor is not None:
        command += ["--selection-floor", repr(args.selection_floor)]
    if args.tau is not None:
        command += ["--tau", repr(args.tau)]
    if args.thresholds is not None:
        command += ["--thresholds", args.thresholds, "--selection-rule", args.selection_rule]
    if args.k is not None:
        command += ["--k", repr(args.k)]
    if args.thresholds_key_by_seed:
        command += ["--thresholds-key-by-seed"]
    if args.models is not None:
        command += ["--models", *args.models]
    if per_pair is None:
        thresholds_block = {
            "mode": "scalar",
            "selection_floor_rel_mse": floor,
            "selection_floor_source": ("default srcontrol.score.EXACT_FLOOR_REL_MSE"
                                       if args.selection_floor is None else "--selection-floor"),
            "tau": tau,
            "tau_source": ("default srcontrol.gap_report.TAU_DETECT" if args.tau is None
                           else "--tau"),
            "defaults": {"EXACT_FLOOR_REL_MSE": EXACT_FLOOR_REL_MSE, "TAU_DETECT": TAU_DETECT},
            "applied_in": ("selection rule; output step (prune_negligible and the canonical-form "
                           "truncation); the scorer's false-positive check"),
        }
    else:
        all_applied = [e["thresholds_applied"] for p in results for e in p["equations"]]
        thresholds_block = {
            "mode": "per (sample, equation)",
            "selection_floor_rel_mse": None,
            "selection_floor_source": (
                f"--thresholds {_rel(per_pair.path)}, --selection-rule {per_pair.rule}"
                + ("" if per_pair.k is None else f", --k {per_pair.k!r}")),
            "tau": None,
            "tau_source": f"TAU_L per (sample, equation) from {_rel(per_pair.path)}",
            "no_scalar_reduction": ("FLOOR_L and TAU_L are applied per (sample, equation) and are "
                                    "not reduced to a scalar aggregate"),
            "selection_rule": per_pair.rule,
            "selection_floor_definition": per_pair.floor_text,
            "k": per_pair.k,
            "thresholds_json": _rel(per_pair.path),
            "thresholds_json_manifest_hash": per_pair.manifest_hash,
            "thresholds_level_dir": per_pair.level_dir,
            "thresholds_rule_definitions": per_pair.rule_definitions,
            **({} if not per_pair.key_by_seed else {"keying": {
                "mode": "sample root seed",
                "option": "--thresholds-key-by-seed",
                "seed_source": "the 'seed' field of each sample's meta.json",
                "thresholds_file_sample_seeds": dict(per_pair.sample_seeds),
                "scored_sample_seeds": {_rel(Path(d)): seed
                                        for seed, d in per_pair._lookup_dir_of_seed.items()},
                "note": ("entries of the thresholds file are resolved by root seed, not by sample "
                         "directory path; this field is absent when they are resolved by resolved "
                         "sample directory path, which is the default"),
            }}),
            "n_pairs": len(all_applied),
            "statistics": per_pair.stats(all_applied),
            "defaults": {"EXACT_FLOOR_REL_MSE": EXACT_FLOOR_REL_MSE, "TAU_DETECT": TAU_DETECT},
            "applied_in": ("selection rule; output step (prune_negligible and the canonical-form "
                           "truncation); the scorer's false-positive check"),
        }
    summary = {
        "command": " ".join(command),
        "manifest_hash": mh,
        "verify_manifest": vm,
        "config": {"name": first["config"], "sha256_file": first["config_sha256_file"],
                   "sha256_canonical_json": first["config_sha256_canonical_json"]},
        "n_pools": len(results),
        "n_runs": sum(len(p) for p in pools),
        "rule": rule_text(floor, tau, per_pair),
        "tau_detect": None if per_pair is not None else tau,
        "exact_floor_relative_mse": None if per_pair is not None else floor,
        "thresholds": thresholds_block,
        **({} if args.models is None else
           {"models": {"model_ids": [m["model_id"] for m in models], "equation_counts": denom}}),
        "counts_note": ("counts overall/mass_action/saturating out of "
                        f"{denom['overall']}/{denom['mass_action']}/{denom['saturating']}"),
        "counts_per_pool": {p["pool"]: {"without": p["counts_without"], "with": p["counts_with"]}
                            for p in results},
        "minimum_over_pools": {"without": minimum([p["counts_without"] for p in results]),
                               "with": minimum([p["counts_with"] for p in results])},
        "minimum_note": "minimum over the pools, each column independently",
        "json": _rel(out / JSON_NAME),
        "pools": results,
    }
    assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
    out.mkdir(parents=True, exist_ok=True)
    (out / JSON_NAME).write_text(json.dumps(_clean(summary), indent=2) + "\n")
    (out / SUMMARY_NAME).write_text(text_summary(summary, denom))
    mo = summary["minimum_over_pools"]
    print(f"minimum over {len(results)} pool(s): without {fmt(mo['without'])} with "
          f"{fmt(mo['with'])}", flush=True)
    print(f"wrote {_rel(out / JSON_NAME)} and {_rel(out / SUMMARY_NAME)}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
