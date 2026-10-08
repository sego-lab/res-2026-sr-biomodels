"""Gap diagnostics v0: why a (run, equation) is not recovered under a selection rule.

    .venv/bin/python -m srcontrol.gap_report --score <score.json> --config <name> --rule <rule> \\
        --out <path under runs/>

Inputs, read only: the score file written by srcontrol.score (which (run, equation) pairs the rule
did not recover, and the row it chose), each run's stored hall of fame (hof/<model>__<var>.json,
cross-checked against pysr/<model>__<var>/hall_of_fame.csv), each run's sample
(<sample>/<model>.npz: X, dXdt, species) and data/models.json deposited_rhs. Nothing is refitted
with PySR; this module imports neither pysr nor roadrunner. The deposited equations are used here
(diagnostics may); nothing in this module is used by srcontrol.fit or srcontrol.score.

Relative loss of an expression on a run's sample: L = mean((f(X) - y)^2) / var(y), with y the
fitted target (dXdt of the equation's variable over all sample rows), var(y) the population
variance (srcontrol.score.target_variance). For a front row, L = stored PySR loss / var(y); PySR's
default loss is this mean squared error, and the module recomputes each front row's loss from its
equation string as a check (loss_recheck).

Diagnostics for each (run, equation) not recovered under the rule:

  D1 data        verdict of srcontrol.identifiability.assess_equation for deposited_rhs on the
                 run's sample (identifiable / not identifiable), with the minimum term
                 distinguishability and detectability, each taken over the terms whose value is
                 finite. Under --multiple-conditions (pooled mode, default off) D1 also records, for
                 every term assess_equation finds not identifiable, that term's distinguishability
                 and detectability as assess_equation reports them, including non-finite values,
                 and the two tolerances they were compared against (tau_distinguish,
                 tau_detect); the minima above are unchanged and still recorded.
  D2 represent.  PySR complexity (1 per node; constants and variables count 1; operators + - * /
                 only, as in the config; an integer power x**k written as k-1 multiplications; a
                 negative constant is one node) of the smallest of several algebraically equal
                 forms of deposited_rhs. Forms: as written (parsed unevaluated, constant
                 subexpressions folded, no rewrites), sympy's evaluated parse, expand, together,
                 cancel (single fraction), factor, the monic canonical form of srcontrol.recovery,
                 apart in each variable, collect in each variable; each form is costed with local
                 rewrites applied to every subexpression (sum: collect in each variable,
                 factor_terms, factor, together, cancel, apart in each variable, expand, horner in
                 each variable, grouping of terms by denominator with each group factored;
                 product: division of numerator and denominator by a monomial of the numerator,
                 absorption of the numeric coefficient or its sign into a sum factor; sum: a
                 negative term is subtracted). Each form yields an explicit tree with that node
                 count, checked by counting the nodes of its printed text and by evaluating the
                 text on the sample. D2 is therefore an upper bound on the minimum complexity of
                 deposited_rhs, not the minimum. Compared with the config's maxsize.
  D3 search      L of deposited_rhs with its deposited coefficients (L_dep) and of a least-squares
                 refit of its skeleton's parameters (scipy.optimize.least_squares, Levenberg-
                 Marquardt, analytic Jacobian, started from the deposited values; L_refit), against
                 the lowest L on the stored front at complexity <= D2 (F_le) and at any complexity
                 (F_all). L_star = min(L_dep, L_refit).
  D4 selection   front rows whose skeleton equals the deposited skeleton
                 (srcontrol.recovery.recovered), with complexity and L, and the row the rule chose.
  D5 alternative front rows with a different skeleton and L <= 1e-20 (the exact_floor threshold).
                 For each, "negligible_terms_only" is true when either (a) removing its
                 canonical-form terms whose relative RMS contribution
                 |coefficient| * ||sensitivity column|| / ||y|| is below TAU_DETECT (1.49e-8,
                 srcontrol.identifiability; sensitivity columns as in docs/identifiability.md, on
                 the row's own denominator) leaves the deposited skeleton, or (b) greedily removing
                 additive operands of its PySR tree while the prediction changes by less than
                 TAU_DETECT relative RMS (||change|| / ||y||, cumulative), then applying (a), leaves
                 the deposited skeleton. (a) covers float coefficients that fail to cancel exactly
                 in together/cancel; (b) covers a small extra subtree that brings a new
                 denominator factor, which multiplies every canonical term.

Mechanism class (first matching condition; FLOOR = 1e-20):
  1. inconclusive     if L_star > FLOOR: the deposited form does not fit the sample to the floor,
                      so D3 cannot separate search from the other classes.
  2. inconclusive     if D1 is identifiable and D5 lists a row that is not negligible_terms_only:
                      a different function fits the sample to the floor, contradicting D1.
  3. data-limited     if D1 is not identifiable.
  4. selection        if D4 lists at least one front row with the deposited skeleton whose L <=
                      FLOOR (the rule chose another row). A deposited-skeleton row above the floor
                      does not qualify (its constants have not converged); such a pair is classed
                      by the remaining rules, normally 6 (search). Changed 2026-09-10: previously
                      any deposited-skeleton row qualified, regardless of L.
  5. representational if D2 > maxsize and F_all > FLOOR: no front row fits to the floor and the
                      smallest form found exceeds maxsize. Conditional: D2 is an upper bound, so a
                      smaller form within maxsize may exist.
  6. search           if D2 <= maxsize, L_star <= FLOOR and F_le > FLOOR: a form of complexity D2
                      within maxsize fits to the floor, and no front row at complexity <= D2 does.
  7. inconclusive     otherwise (for example D2 <= maxsize and a front row at complexity <= D2 fits
                      to the floor with a skeleton that differs from the deposited one by
                      negligible terms only; or D2 > maxsize and a front row fits to the floor).
Every condition that holds is also listed per row (conditions_met), so a row that meets both the
selection and the search condition shows both; the class is the first in the order above.

Under --multiple-conditions (pooled mode, default off) the rule order above is not allowed to decide
between two mechanism conditions. A row whose conditions hold two or more of the four mechanism
conditions (3 data-limited, 4 selection, 5 representational, 6 search) carries the further
condition key multiple_mechanism_conditions and is classed inconclusive, instead of taking the
first of them in the order above. Conditions 1 (deposited_not_at_floor) and 2
(contradiction_d1_d5) keep their precedence and stay inconclusive conditions, and
multiple_mechanism_conditions is an inconclusive condition too. No threshold, no diagnostic and no
other condition changes; the option moves the boundary between attributed and inconclusive only.
With the option off every output is exactly as before.

Output: the JSON at --out and a text table next to it (same stem, .txt). Both carry the
manifest_hash and the data/verify_manifest.py output. Statement of the diagnostics and the rule:
docs/gap_report.md.
"""

from __future__ import annotations

import argparse
import ast
import csv
import itertools
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import sympy
from scipy.optimize import least_squares
from sympy.parsing.sympy_parser import parse_expr

from srcontrol.identifiability import TAU_DETECT, TAU_DISTINGUISH, assess_equation
from srcontrol.recovery import (MODELS_PATH, REPO_ROOT, VERIFY_MANIFEST, _TRANSFORMATIONS,
                                canonical_form, parse, recovered, skeleton, symbol_table)
from srcontrol.score import (CLASSES, EXACT_FLOOR_REL_MSE, M292, RULES, _clean, _sample_dir,
                             target_variance, to_sympy)

RUNS_DIR = REPO_ROOT / "runs"
FLOOR = EXACT_FLOOR_REL_MSE
PYSR_DEFAULT_MAXSIZE = 30
PYSR_DEFAULT_BINARY = ["+", "-", "*", "/"]
MECHANISMS = ("data-limited", "representational", "search", "selection", "inconclusive")
# The four mechanism conditions of the class rule, in its own order; conditions 1
# (deposited_not_at_floor), 2 (contradiction_d1_d5) and, under --multiple-conditions,
# multiple_mechanism_conditions are inconclusive conditions and are not among them.
MECHANISM_CONDITIONS = ("data-limited", "selection", "representational", "search")
REWRITE_DEPTH = 8

CLASS_RULE = [
    "1. inconclusive if L_star > 1e-20 (deposited form does not fit the sample to the floor)",
    "2. inconclusive if D1 identifiable and D5 has a row that is not negligible_terms_only "
    "(a different function fits to the floor, contradicting D1)",
    "3. data-limited if D1 not identifiable",
    "4. selection if D4 has a front row with the deposited skeleton and L <= 1e-20 (the floor); "
    "a deposited-skeleton row above the floor is not selection (changed 2026-09-10)",
    "5. representational if D2 > maxsize and F_all > 1e-20 (conditional: D2 is an upper bound)",
    "6. search if D2 <= maxsize and L_star <= 1e-20 and F_le > 1e-20",
    "7. inconclusive otherwise",
]

# The rule under --multiple-conditions (pooled mode). CLASS_RULE above is the rule
# with the option off and is left unchanged so that every stored report reproduces field for field.
CLASS_RULE_MULTIPLE = [
    CLASS_RULE[0],
    CLASS_RULE[1],
    "2b. inconclusive if two or more of the four mechanism conditions (3 data-limited, "
    "4 selection, 5 representational, 6 search) hold: condition key "
    "multiple_mechanism_conditions, an inconclusive condition. The rule order does not decide "
    "between mechanism conditions; conditions 1 and 2 keep their "
    "precedence",
    *CLASS_RULE[2:],
]


# ---------------------------------------------------------------------------------------------
# Printed-tree node count and evaluation (PySR equation strings and D2 tree texts)
# ---------------------------------------------------------------------------------------------

_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}


def _const(node) -> float | None:
    """Value of a constant leaf: a number, or a unary minus/plus on a number (one node)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))):
        v = float(node.operand.value)
        return -v if isinstance(node.op, ast.USub) else v
    return None


def tree_nodes(text: str) -> int:
    """Node count of an arithmetic expression string (+ - * / binary, constants, names)."""
    def count(node) -> int:
        if _const(node) is not None or isinstance(node, ast.Name):
            return 1
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return 1 + count(node.left) + count(node.right)
        raise ValueError(f"unsupported node {ast.dump(node)} in {text!r}")
    return count(ast.parse(text, mode="eval").body)


def tree_eval(text: str, env: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate an arithmetic expression string with numpy, names bound through env."""
    def ev(node):
        c = _const(node)
        if c is not None:
            return c
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)  # produced by tree pruning only
        raise ValueError(f"unsupported node {ast.dump(node)} in {text!r}")
    with np.errstate(all="ignore"):
        return np.broadcast_to(np.asarray(ev(ast.parse(text, mode="eval").body), dtype=float),
                               (len(next(iter(env.values()))),)).copy()


# ---------------------------------------------------------------------------------------------
# D2: complexity of algebraically equal forms
# ---------------------------------------------------------------------------------------------

INF = (math.inf, "")


def _num_text(c: sympy.Expr) -> str:
    return repr(float(c))


def _chain(items: list[tuple[int, str]], op: str) -> tuple[int, str]:
    """Left-nested binary chain of items with one operator."""
    cost, text = items[0]
    for c, t in items[1:]:
        cost, text = cost + 1 + c, f"({text} {op} {t})"
    return cost, text


def _fold(e: sympy.Expr) -> sympy.Expr:
    """Fold constant subexpressions of an unevaluated expression to numbers; keep the rest."""
    if not e.args:
        return e
    if not e.free_symbols:
        return sympy.nsimplify(e.doit(), rational=True)
    return e.func(*[_fold(a) for a in e.args], evaluate=False)


class TreeCost:
    """Smallest node count found for a sympy expression as a + - * / tree, with the tree text."""

    def __init__(self, symbols: Sequence[sympy.Symbol], rewrites: bool = True):
        self.symbols = list(symbols)
        self.rewrites_on = rewrites
        self.memo: dict = {}
        self.active: set = set()

    def best(self, e: sympy.Expr, depth: int = 0) -> tuple[float, str]:
        key = (e, depth >= REWRITE_DEPTH)
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            return self.struct(e, REWRITE_DEPTH)
        self.active.add(key)
        cands = [self.struct(e, depth)]
        if self.rewrites_on and depth < REWRITE_DEPTH:
            for r in self._rewrites(e):
                if r != e:
                    cands.append(self.struct(r, depth + 1))
        self.active.discard(key)
        res = min(cands, key=lambda ct: (ct[0], len(ct[1])))
        self.memo[key] = res
        return res

    # structure -------------------------------------------------------------------------------

    def struct(self, e: sympy.Expr, depth: int) -> tuple[float, str]:
        if e.is_Symbol:
            return 1, e.name
        if e.is_Number:
            if not e.is_finite:
                return INF
            return 1, _num_text(e)
        if e.is_Add:
            return self._add(list(e.args), depth)
        if e.is_Mul:
            return self._mul(e, depth)
        if e.is_Pow:
            b, k = e.args
            if k.is_Integer and int(k) >= 1:
                cb, tb = self.best(b, depth)
                return _chain([(cb, tb)] * int(k), "*")
            if k.is_Integer and int(k) <= -1:
                return self._mul(e, depth)
            return INF
        return INF

    def _neg(self, t: sympy.Expr) -> sympy.Expr:
        return sympy.Mul(-1, t)

    def _add(self, terms: list[sympy.Expr], depth: int) -> tuple[float, str]:
        pos = [self.best(t, depth) for t in terms]
        neg = [self.best(self._neg(t), depth) for t in terms]
        if any(p[0] == math.inf and n[0] == math.inf for p, n in zip(pos, neg)):
            return INF
        best_total, best_text = math.inf, ""
        for first in range(len(terms)):
            if pos[first][0] == math.inf:
                continue
            cost, text = pos[first]
            for i in range(len(terms)):
                if i == first:
                    continue
                if pos[i][0] <= neg[i][0]:
                    cost, text = cost + 1 + pos[i][0], f"({text} + {pos[i][1]})"
                else:
                    cost, text = cost + 1 + neg[i][0], f"({text} - {neg[i][1]})"
            if cost < best_total:
                best_total, best_text = cost, text
        return best_total, best_text

    def _factors(self, e: sympy.Expr):
        """Flattened (coefficient, numerator factors, denominator factors) of a product."""
        coeff = sympy.Integer(1)
        num: list[sympy.Expr] = []
        den: list[sympy.Expr] = []
        stack = [(e, 1)]
        while stack:
            f, sign = stack.pop()
            if f.is_Mul:
                stack.extend((a, sign) for a in f.args)
            elif f.is_Number:
                coeff = coeff * f if sign > 0 else coeff / f
            elif f.is_Pow and f.args[1].is_Integer and int(f.args[1]) < 0:
                k = -int(f.args[1])
                base = f.args[0]
                stack.append((base if k == 1 else sympy.Pow(base, k, evaluate=False), -sign))
            elif sign > 0:
                num.append(f)
            else:
                den.append(f)
        return coeff, num, den

    def _product(self, items: list[tuple[float, str]]) -> tuple[float, str]:
        if not items:
            return 1, "1.0"
        if any(c == math.inf for c, _ in items):
            return INF
        return _chain(sorted(items, key=lambda ct: (ct[0], ct[1])), "*")

    def _fraction(self, num_items, den_items) -> tuple[float, str]:
        n = self._product(num_items)
        if not den_items:
            return n
        d = self._product(den_items)
        if n[0] == math.inf or d[0] == math.inf:
            return INF
        return n[0] + 1 + d[0], f"({n[1]} / {d[1]})"

    def _rescaled(self, f: sympy.Expr, depth: int) -> tuple[sympy.Expr, tuple[float, str]]:
        """(scale a, best tree of f/a) over a in {1} and the numeric coefficients of the terms of
        the sum f, the cheapest f/a (ties to a = 1)."""
        best_scale, best_tree = sympy.Integer(1), self.best(f, depth)
        scales = {t.as_coeff_Mul()[0] for t in f.args} - {sympy.Integer(1), sympy.Integer(0)}
        for a in sorted(scales, key=str):
            tree = self.best(sympy.Mul(1 / a, f), depth)
            if tree[0] < best_tree[0]:
                best_scale, best_tree = a, tree
        return best_scale, best_tree

    def _mul(self, e: sympy.Expr, depth: int) -> tuple[float, str]:
        coeff, num, den = self._factors(e)
        num_items, den_items = [], []
        num, den = list(num), list(den)
        for i, f in enumerate(num):
            if f.is_Add:
                a, tree = self._rescaled(f, depth)
                coeff, num[i] = coeff * a, sympy.Mul(1 / a, f)
                num_items.append(tree)
            else:
                num_items.append(self.best(f, depth))
        for i, f in enumerate(den):
            if f.is_Add:
                a, tree = self._rescaled(f, depth)
                coeff, den[i] = coeff / a, sympy.Mul(1 / a, f)
                den_items.append(tree)
            else:
                den_items.append(self.best(f, depth))
        options = []
        const = [] if coeff == 1 else [(1, _num_text(coeff))]
        options.append(self._fraction(num_items + const, den_items))
        if coeff != 1:
            # absorb the coefficient (or, for -1, the sign) into one sum factor
            for i, f in enumerate(num):
                if f.is_Add:
                    items = list(num_items)
                    items[i] = self.best(sympy.Mul(coeff, f), depth)
                    options.append(self._fraction(items, den_items))
            for i, f in enumerate(den):
                if f.is_Add:
                    items = list(den_items)
                    items[i] = self.best(sympy.Mul(1 / coeff, f), depth)
                    options.append(self._fraction(num_items, items))
        return min(options, key=lambda ct: (ct[0], len(ct[1])))

    # rewrites --------------------------------------------------------------------------------

    def _rewrites(self, e: sympy.Expr) -> list[sympy.Expr]:
        out: list[sympy.Expr] = []
        syms = sorted(e.free_symbols, key=str)
        if not syms:
            return out

        def attempt(fn):
            try:
                r = fn()
            except Exception:  # a rewrite that does not apply is skipped
                return
            if isinstance(r, sympy.Expr) and not r.has(sympy.nan, sympy.zoo):
                out.append(r)

        if e.is_Add:
            for s in syms:
                attempt(lambda s=s: sympy.collect(e, s))
                attempt(lambda s=s: sympy.apart(e, s))
            attempt(lambda: sympy.factor_terms(e))
            attempt(lambda: sympy.factor(e))
            attempt(lambda: sympy.together(e))
            attempt(lambda: sympy.cancel(e))
            attempt(lambda: sympy.expand(e))
            attempt(lambda: self._group_by_denominator(e))
            attempt(lambda: self._group_by_coefficient(e))
            for s in syms:
                attempt(lambda s=s: self._extract(e, s))
            if e.is_polynomial(*syms):
                for s in syms:
                    attempt(lambda s=s: sympy.horner(e, wrt=s))
        elif e.is_Mul or (e.is_Pow and e.args[1].is_Integer and int(e.args[1]) < 0):
            coeff, num, den = self._factors(e)
            if den and any(d.is_Add for d in den):
                numerator = sympy.Mul(coeff, *num)
                denominator = sympy.Mul(*den)
                monomials = set()
                for f in num:
                    if f.is_Symbol:
                        monomials.add(f)
                    elif f.is_Pow and f.args[0].is_Symbol and f.args[1].is_Integer:
                        for k in range(1, int(f.args[1]) + 1):
                            monomials.add(f.args[0] ** k)
                for m in sorted(monomials, key=str):
                    attempt(lambda m=m: sympy.Mul(
                        numerator / m, sympy.Pow(sympy.expand(denominator / m), -1)))
            attempt(lambda: sympy.expand(e))
            attempt(lambda: sympy.factor(e))
        return out

    @staticmethod
    def _extract(e: sympy.Expr, s: sympy.Symbol) -> sympy.Expr:
        """s * (sum of t/s over the terms t with a factor s**k, k >= 1) + the other terms."""
        def has_factor(t):
            for f in sympy.Mul.make_args(t):
                if f == s or (f.is_Pow and f.args[0] == s and f.args[1].is_Integer
                              and int(f.args[1]) >= 1):
                    return True
            return False
        inner = [t for t in e.args if has_factor(t)]
        rest = [t for t in e.args if not has_factor(t)]
        if len(inner) < 2:
            raise ValueError("fewer than two terms with the factor")
        product = sympy.Mul(s, sympy.Add(*[t / s for t in inner]), evaluate=False)
        return sympy.Add(product, *rest, evaluate=False) if rest else product

    @staticmethod
    def _group_by_coefficient(e: sympy.Expr) -> sympy.Expr:
        """Terms whose numeric coefficients have equal magnitude c != 1 written as c * (sum)."""
        groups: dict = {}
        for t in e.args:
            c, r = t.as_coeff_Mul()
            groups.setdefault(abs(c), []).append(sympy.sign(c) * r)
        if all(len(v) < 2 or k == 1 for k, v in groups.items()):
            raise ValueError("no group")
        terms = []
        for c, rs in groups.items():
            if len(rs) >= 2 and c != 1:
                terms.append(sympy.Mul(c, sympy.Add(*rs), evaluate=False))
            else:
                terms.extend(c * r for r in rs)
        return sympy.Add(*terms, evaluate=False)

    @staticmethod
    def _group_by_denominator(e: sympy.Expr) -> sympy.Expr:
        groups: dict = {}
        for t in sympy.Add.make_args(e):
            n, d = sympy.fraction(sympy.together(t))
            d = sympy.expand(d)
            lead = sympy.Poly(d, *sorted(d.free_symbols, key=str)).LC() if d.free_symbols else d
            n, d = sympy.expand(n / lead), sympy.expand(d / lead)
            groups.setdefault(d, []).append(n)
        return sympy.Add(*[sympy.factor(sympy.Add(*ns)) / sympy.factor(d)
                           for d, ns in groups.items()])


def d2_complexity(deposited: str, species: Sequence[str], X: np.ndarray, maxsize: int) -> dict:
    """Smallest PySR complexity found over algebraically equal forms of deposited_rhs."""
    table = symbol_table(species)
    syms = [table[s] for s in species]
    written = _fold(parse_expr(deposited, local_dict=dict(table), transformations=_TRANSFORMATIONS,
                               evaluate=False))
    e = parse(deposited, species)
    form = canonical_form(deposited, species)
    monic = form.with_coefficients([t.coefficient for t in form.parameterized])
    forms: dict[str, sympy.Expr] = {
        "as_written": written,
        "parsed": e,
        "expand": sympy.expand(e),
        "together": sympy.together(e),
        "cancel": sympy.cancel(sympy.together(e)),
        "factor": sympy.factor(e),
        "monic_canonical": monic,
    }
    for s in sorted(e.free_symbols, key=str):
        try:
            forms[f"apart_{s.name}"] = sympy.apart(e, s)
        except Exception:
            pass
        forms[f"collect_{s.name}"] = sympy.collect(sympy.expand(e), s)
    literal = TreeCost(syms, rewrites=False).best(written)
    tc = TreeCost(syms)
    results = {}
    env = {s: X[:, i] for i, s in enumerate(species)}
    f_dep = sympy.lambdify(syms, e, modules="numpy")
    y_dep = np.broadcast_to(np.asarray(f_dep(*X.T), dtype=float), (X.shape[0],))
    scale = float(np.sqrt(np.mean(y_dep ** 2))) or 1.0
    for name, fe in [("as_written_no_rewrites", None), *forms.items()]:
        cost, text = literal if fe is None else tc.best(fe)
        if cost == math.inf:
            results[name] = {"complexity": None, "tree": None}
            continue
        nodes = tree_nodes(text)
        diff = float(np.sqrt(np.mean((tree_eval(text, env) - y_dep) ** 2)) / scale)
        if nodes != cost:
            raise AssertionError(f"{deposited}: form {name}: cost {cost} != printed nodes {nodes}")
        results[name] = {"complexity": int(cost), "tree": text, "rel_rms_diff_on_sample": diff}
    valid = {k: v for k, v in results.items()
             if v["complexity"] is not None and v["rel_rms_diff_on_sample"] <= 1e-10}
    order = list(results)
    best = min(valid, key=lambda k: (valid[k]["complexity"], order.index(k)))
    return {
        "complexity": valid[best]["complexity"],
        "form": best,
        "tree": valid[best]["tree"],
        "maxsize": maxsize,
        "within_maxsize": valid[best]["complexity"] <= maxsize,
        "is_upper_bound": True,
        "forms": results,
    }


# ---------------------------------------------------------------------------------------------
# D3: relative losses
# ---------------------------------------------------------------------------------------------


def deposited_losses(deposited: str, species: Sequence[str], X: np.ndarray, y: np.ndarray,
                     var_y: float) -> dict:
    syms = [symbol_table(species)[s] for s in species]
    e = parse(deposited, species)
    f = sympy.lambdify(syms, e, modules="numpy")
    y_dep = np.broadcast_to(np.asarray(f(*X.T), dtype=float), y.shape)
    l_dep = float(np.mean((y_dep - y) ** 2)) / var_y

    sk = skeleton(deposited, species)
    params = list(sk.parameters)
    p0 = np.array([float(c) for c in sk.coefficients])
    fr = sympy.lambdify(syms + params, sk.expr, modules="numpy")
    jac_exprs = [sympy.diff(sk.expr, p) for p in params]
    fj = sympy.lambdify(syms + params, jac_exprs, modules="numpy")
    cols = X.T

    def resid(p):
        return np.broadcast_to(np.asarray(fr(*cols, *p), dtype=float), y.shape) - y

    def jac(p):
        return np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), y.shape)
                                for c in fj(*cols, *p)])

    l_start = float(np.mean(resid(p0) ** 2)) / var_y
    t0 = time.time()
    sol = least_squares(resid, p0, jac=jac, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=2000, x_scale="jac")
    l_refit = float(np.mean(sol.fun ** 2)) / var_y
    if l_refit > l_start:  # keep the better of start and end (the start is feasible)
        l_refit_used, p_used = l_start, p0
    else:
        l_refit_used, p_used = l_refit, sol.x
    rel_change = [float(abs(a - b) / abs(b)) if b != 0 else None for a, b in zip(p_used, p0)]
    return {
        "L_dep": l_dep,
        "L_dep_skeleton_form": l_start,
        "L_refit": l_refit_used,
        "L_star": min(l_dep, l_refit_used),
        "refit": {"n_parameters": len(params), "status": int(sol.status),
                  "message": str(sol.message), "nfev": int(sol.nfev),
                  "max_rel_parameter_change": max((r for r in rel_change if r is not None),
                                                  default=None),
                  "wall_s": time.time() - t0},
    }


# ---------------------------------------------------------------------------------------------
# D4 / D5: front rows
# ---------------------------------------------------------------------------------------------


def _term_contributions(form, species, X, y) -> list[float]:
    """Relative RMS contribution of every parameterized term of a canonical form (numerator
    terms, then non-lead denominator terms): |coef| * ||h|| / ||y||, h as in
    docs/identifiability.md, on the form's own denominator."""
    syms = [symbol_table(species)[s] for s in species]

    def values(expr):
        g = sympy.lambdify(syms, expr, modules="numpy")
        return np.broadcast_to(np.asarray(g(*X.T), dtype=float), y.shape)

    D = sum(float(t.coefficient) * values(t.remainder) for t in form.denominator)
    y_norm = float(np.linalg.norm(y))
    out = []
    with np.errstate(all="ignore"):
        for t in form.numerator:
            h = values(t.remainder) / D
            out.append(abs(float(t.coefficient)) * float(np.linalg.norm(h)) / y_norm)
        for t in form.denominator[1:]:
            h = -y * values(t.remainder) / D
            out.append(abs(float(t.coefficient)) * float(np.linalg.norm(h)) / y_norm)
    return out


def _removals(node) -> list:
    """Copies of the tree with one operand of one + or - node removed (a - b -> a or -b)."""
    out = []
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            out += [node.right, node.left]
        elif isinstance(node.op, ast.Sub):
            out += [node.left, ast.UnaryOp(op=ast.USub(), operand=node.right)]
        out += [ast.BinOp(left=v, op=node.op, right=node.right) for v in _removals(node.left)]
        out += [ast.BinOp(left=node.left, op=node.op, right=v) for v in _removals(node.right)]
    elif isinstance(node, ast.UnaryOp) and _const(node) is None:
        out += [ast.UnaryOp(op=node.op, operand=v) for v in _removals(node.operand)]
    return out


def prune_negligible(equation: str, env: dict, y: np.ndarray,
                     tau: float = TAU_DETECT) -> tuple[str, float]:
    """Greedily remove additive operands of the PySR tree while the prediction changes by less
    than tau (default TAU_DETECT) relative RMS (||change|| / ||y||, cumulative against the
    unpruned tree); each step removes the operand with the smallest change. Returns (pruned text,
    change)."""
    y_norm = float(np.linalg.norm(y))
    tree = ast.parse(equation, mode="eval").body
    base = tree_eval(equation, env)
    change = 0.0
    while True:
        best = None
        for cand in _removals(tree):
            text = ast.unparse(cand)
            d = float(np.linalg.norm(tree_eval(text, env) - base)) / y_norm
            if d < tau and (best is None or d < best[1]):
                best = (cand, d)
        if best is None:
            return ast.unparse(tree), change
        tree, change = best


def _truncate(cand_skeleton, species, X, y,
              tau: float = TAU_DETECT) -> tuple[str, list[str], float | None]:
    """Skeleton after removing canonical-form terms with contribution below tau (default
    TAU_DETECT)."""
    form = cand_skeleton.form
    contrib = _term_contributions(form, species, X, y)
    n = len(form.numerator)
    keep_num = [t for t, c in zip(form.numerator, contrib[:n]) if not (c < tau)]
    keep_den = [t for t, c in zip(form.denominator[1:], contrib[n:]) if not (c < tau)]
    dropped = ([sympy.sstr(t.remainder) for t, c in zip(form.numerator, contrib[:n])
                if c < tau]
               + [sympy.sstr(t.remainder) + " (denominator)"
                  for t, c in zip(form.denominator[1:], contrib[n:]) if c < tau])
    num = sympy.Add(*[t.coefficient * t.remainder for t in keep_num])
    den = form.denominator[0].remainder + sympy.Add(*[t.coefficient * t.remainder
                                                      for t in keep_den])
    try:
        truncated = skeleton(num / den, species).text
    except Exception as exc:
        truncated = f"error: {exc!r}"
    return truncated, dropped, max((c for c in contrib if c < tau), default=None)


def negligible_terms_only(cand_skeleton, dep_skeleton, species, X, y, equation: str,
                          variable_names: dict, env: dict, tau: float = TAU_DETECT) -> dict:
    """Whether a floor row differs from the deposited skeleton by negligible terms only:
    (a) its canonical-form terms with contribution < tau removed, or (b) its PySR tree with
    additive operands removed while the prediction changes by < tau relative RMS
    (prune_negligible), then (a) on the pruned expression; either gives the deposited skeleton.
    tau defaults to TAU_DETECT (axis levels: TAU_L, docs/gap_report.md)."""
    truncated, dropped, max_dropped = _truncate(cand_skeleton, species, X, y, tau)
    out = {"canonical_truncation": {"dropped_terms": dropped, "skeleton": truncated,
                                    "max_dropped_contribution": max_dropped,
                                    "gives_deposited": truncated == dep_skeleton.text}}
    method = "canonical_truncation" if truncated == dep_skeleton.text else None
    pruned_text, change = prune_negligible(equation, env, y, tau)
    pr = {"equation": pruned_text, "change_rel_rms": change, "skeleton": None,
          "skeleton_after_truncation": None, "gives_deposited": False}
    if pruned_text != equation:
        try:
            psk = skeleton(to_sympy(pruned_text, variable_names), species)
            pr["skeleton"] = psk.text
            pt, _, _ = _truncate(psk, species, X, y, tau)
            pr["skeleton_after_truncation"] = pt
            pr["gives_deposited"] = dep_skeleton.text in (psk.text, pt)
        except Exception as exc:
            pr["skeleton"] = f"error: {exc!r}"
    out["tree_pruning"] = pr
    if method is None and pr["gives_deposited"]:
        method = "tree_pruning"
    out["negligible_terms_only"] = method is not None
    out["method"] = method
    return out


def front_diagnostics(front, variable_names, species, deposited, X, y, var_y,
                      floor: float = FLOOR, tau: float = TAU_DETECT) -> dict:
    """Per front row: complexity, L, skeleton; D5 alternative test for different-skeleton rows
    with L <= floor. floor and tau default to FLOOR and TAU_DETECT (axis levels: FLOOR_L and
    TAU_L, docs/gap_report.md)."""
    env = {x: X[:, species.index(s)] for x, s in variable_names.items()}
    dep_sk = skeleton(deposited, species)
    rows = []
    for i, row in enumerate(front):
        rel = float(row["loss"]) / var_y
        info = {"index": i, "complexity": int(row["complexity"]), "L": rel,
                "equation": row["equation"], "skeleton": None, "deposited_skeleton": False,
                "error": None}
        try:
            nodes = tree_nodes(row["equation"])
            info["printed_nodes"] = nodes
            y_hat = tree_eval(row["equation"], env)
            info["L_recomputed"] = float(np.mean((y_hat - y) ** 2)) / var_y
        except Exception as exc:
            info["printed_nodes"], info["L_recomputed"] = None, None
            info["error"] = f"evaluation: {exc!r}"
        try:
            expr = to_sympy(row["equation"], variable_names)
            rec = recovered(expr, deposited, species)
            info["skeleton"] = rec.candidate.text
            info["deposited_skeleton"] = bool(rec.recovered)
            info["_skeleton_obj"] = rec.candidate
        except Exception as exc:
            info["error"] = f"skeleton: {exc!r}"
        rows.append(info)
    for info in rows:
        sk = info.pop("_skeleton_obj", None)
        if sk is not None and not info["deposited_skeleton"] and info["L"] <= floor:
            info["alternative"] = negligible_terms_only(sk, dep_sk, species, X, y,
                                                        info["equation"], variable_names, env,
                                                        tau)
    return {"rows": rows, "deposited_skeleton": dep_sk.text}


# ---------------------------------------------------------------------------------------------
# Per (run, equation)
# ---------------------------------------------------------------------------------------------


def d1_record(a: dict, tau_distinguish: float = TAU_DISTINGUISH, tau_detect: float = TAU_DETECT,
              term_values: bool = False) -> dict:
    """D1 as analyse and srcontrol.pooled_gap._d1 summarize an assess_equation result.

    term_values False (the default) returns exactly the four fields both paths wrote before
    the --multiple-conditions option: the verdict, the non-identifiable term list and the minimum
    distinguishability and detectability over the terms whose value is finite
    (srcontrol.identifiability._finite returns a string for a non-finite value).

    term_values True adds, for every term assess_equation found not identifiable, that term's
    distinguishability and detectability exactly as assess_equation reports them, non-finite
    values included, and records the two tolerances they were compared against. Nothing is
    recomputed and no threshold is changed: assess_equation has already decided the verdict with
    these values and these tolerances."""
    dist = [t["distinguishability"] for t in a["terms"] if isinstance(t["distinguishability"],
                                                                     float)]
    det = [t["detectability"] for t in a["terms"] if isinstance(t["detectability"], float)]
    out = {"verdict": a["verdict"], "non_identifiable_terms": a["non_identifiable_terms"],
           "min_distinguishability": min(dist) if dist else None,
           "min_detectability": min(det) if det else None}
    if term_values:
        out["tau_distinguish"] = float(tau_distinguish)
        out["tau_detect"] = float(tau_detect)
        out["minima_over"] = ("terms whose value is finite; the per-term values below include "
                              "non-finite values (multiple-condition rule)")
        out["not_identifiable_term_values"] = [
            {"term": t["term"] + (" (denominator)" if t["position"] == "denominator" else ""),
             "position": t["position"], "lead": t["lead"],
             "distinguishability": t["distinguishability"],
             "detectability": t["detectability"],
             "reasons": t["reasons"]}
            for t in a["terms"] if not t["identifiable"]]
    return out


def classify(d1: dict, d2: dict, d3: dict, d4: dict, d5: dict, maxsize: int,
             floor: float = FLOOR, multiple_conditions: bool = False) -> dict:
    """Mechanism class (first matching condition). floor defaults to FLOOR (axis levels:
    FLOOR_L, docs/gap_report.md); D4 at_floor and D5 must be computed with the same floor.

    multiple_conditions False (the default) is the rule of CLASS_RULE, unchanged. True is the rule of
    CLASS_RULE_MULTIPLE: a pair whose conditions hold two or more
    of the four mechanism conditions carries the condition key multiple_mechanism_conditions and
    is inconclusive, rather than taking the first of them in the rule order; conditions 1 and 2
    keep their precedence and stay inconclusive conditions. No threshold and no diagnostic
    changes."""
    ident = d1["verdict"] == "identifiable"
    c2 = d2["complexity"]
    L_star, F_le, F_all = d3["L_star"], d3["F_le"], d3["F_all"]
    non_negl = [r for r in d5["rows"] if not r["negligible_terms_only"]]
    conds = {
        "deposited_not_at_floor": L_star > floor,
        "contradiction_d1_d5": ident and bool(non_negl),
        "data-limited": not ident,
        "selection": any(r["at_floor"] for r in d4["deposited_skeleton_rows"]),
        "representational": c2 > maxsize and F_all > floor,
        "search": c2 <= maxsize and L_star <= floor and F_le > floor,
    }
    mech_met = [k for k in MECHANISM_CONDITIONS if conds[k]]
    if multiple_conditions:
        conds["multiple_mechanism_conditions"] = len(mech_met) >= 2
    if conds["deposited_not_at_floor"]:
        cls = "inconclusive"
    elif conds["contradiction_d1_d5"]:
        cls = "inconclusive"
    elif multiple_conditions and conds["multiple_mechanism_conditions"]:
        cls = "inconclusive"
    elif conds["data-limited"]:
        cls = "data-limited"
    elif conds["selection"]:
        cls = "selection"
    elif conds["representational"]:
        cls = "representational"
    elif conds["search"]:
        cls = "search"
    else:
        cls = "inconclusive"

    def g(v):
        return "none" if v is None or v == math.inf else f"{v:.3g}"

    dep_rows = d4["deposited_skeleton_rows"]
    chosen = d4["chosen"]
    parts = [
        f"D1 {d1['verdict']}",
        f"D2 {c2} {'<=' if c2 <= maxsize else '>'} maxsize {maxsize} (form {d2['form']})",
        f"D3 L_dep {g(d3['L_dep'])}, L_refit {g(d3['L_refit'])}, F_le {g(F_le)}"
        + (f" (c={d3['F_le_complexity']})" if d3["F_le_complexity"] is not None else "")
        + f", F_all {g(F_all)} (c={d3['F_all_complexity']})",
        "D4 deposited-skeleton rows " + (", ".join(f"c={r['complexity']} L={g(r['L'])}"
                                                   for r in dep_rows) or "none")
        + f"; chosen c={chosen['complexity']} L={g(chosen['L'])} ({chosen.get('branch')})",
        "D5 " + (", ".join(f"c={r['complexity']} L={g(r['L'])}"
                           + (" negligible-terms-only" if r["negligible_terms_only"] else
                              " different function") for r in d5["rows"]) or "none"),
    ]
    if multiple_conditions:
        parts.append(f"multiple-condition rule: {len(mech_met)} mechanism condition(s) met "
                     f"({', '.join(mech_met) or 'none'})"
                     + ("; two or more, so inconclusive under multiple_mechanism_conditions"
                        if conds["multiple_mechanism_conditions"] else ""))
    return {"class": cls, "conditions_met": [k for k, v in conds.items() if v],
            "reason": "; ".join(parts)}


def analyse(run_res: dict, eq_row: dict, model: dict, sample_dir: Path, maxsize: int, rule: str,
            caches: dict) -> dict:
    run = REPO_ROOT / run_res["run"]
    mid, var = eq_row["model_id"], eq_row["variable"]
    species = list(model["dynamic_species"])
    deposited = eq_row["deposited_rhs"]
    hof = json.loads((run / "hof" / f"{mid}__{var}.json").read_text())
    front = hof["hall_of_fame"]

    csv_path = run / "pysr" / f"{mid}__{var}" / "hall_of_fame.csv"
    csv_check = None
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
        csv_check = (len(raw) == len(front) and all(
            int(r["Complexity"]) == int(h["complexity"]) for r, h in zip(raw, front)))

    data = np.load(sample_dir / f"{mid}.npz")
    names = [str(s) for s in data["species"]]
    if names != species:
        raise SystemExit(f"{sample_dir}/{mid}.npz: species {names} differ from {species}")
    Xa, dX = np.asarray(data["X"], dtype=float), np.asarray(data["dXdt"], dtype=float)
    R, M, S = Xa.shape
    X = Xa.reshape(R * M, S)
    y = dX[..., names.index(var)].reshape(R * M)
    var_y, n_rows = target_variance(sample_dir, model, var)
    if abs(var_y - float(eq_row["target_variance"])) > 1e-12 * abs(var_y):
        raise SystemExit(f"{mid}:{var}: var(y) {var_y} differs from score file "
                         f"{eq_row['target_variance']}")

    key1 = (str(sample_dir), mid, var)
    if key1 not in caches["d1"]:
        caches["d1"][key1] = d1_record(assess_equation(deposited, species, X, y))
    d1 = caches["d1"][key1]

    key2 = (mid, var, maxsize)
    if key2 not in caches["d2"]:
        caches["d2"][key2] = d2_complexity(deposited, species, X, maxsize)
    d2 = caches["d2"][key2]
    c2 = d2["complexity"]

    key3 = (str(sample_dir), mid, var)
    if key3 not in caches["d3"]:
        caches["d3"][key3] = deposited_losses(deposited, species, X, y, var_y)
    d3 = dict(caches["d3"][key3])

    fd = front_diagnostics(front, hof["variable_names"], species, deposited, X, y, var_y)
    rows = fd["rows"]
    le = [r for r in rows if r["complexity"] <= c2]
    best_le = min(le, key=lambda r: r["L"]) if le else None
    best_all = min(rows, key=lambda r: r["L"])
    d3.update({
        "F_le": best_le["L"] if best_le else math.inf,
        "F_le_complexity": best_le["complexity"] if best_le else None,
        "F_all": best_all["L"],
        "F_all_complexity": best_all["complexity"],
        "deposited_below_front_le": d3["L_star"] < (best_le["L"] if best_le else math.inf),
        "deposited_below_front_all": d3["L_star"] < best_all["L"],
    })
    checked = [r for r in rows if r["L_recomputed"] is not None and r["L"] > 1e-12]
    loss_recheck = {
        "rows_compared": len(checked),
        "max_rel_diff": max((abs(r["L_recomputed"] - r["L"]) / r["L"] for r in checked),
                            default=None),
        "rows_with_L_le_1e-12_not_compared": sum(1 for r in rows if r["L"] <= 1e-12),
    }
    complexity_check = {
        "rows": len(rows),
        "printed_nodes_equal_pysr_complexity": sum(1 for r in rows
                                                   if r.get("printed_nodes") == r["complexity"]),
    }

    sel = eq_row["rules"][rule]
    chosen = {"index": sel.get("selected_index"), "complexity": sel.get("complexity"),
              "L": (float(sel["loss"]) / var_y) if sel.get("loss") is not None else None,
              "branch": sel.get("branch"), "skeleton": sel.get("candidate_skeleton"),
              "expression": sel.get("expression")}
    d4 = {"deposited_skeleton": fd["deposited_skeleton"],
          "deposited_skeleton_rows": [{"index": r["index"], "complexity": r["complexity"],
                                       "L": r["L"], "at_floor": r["L"] <= FLOOR}
                                      for r in rows if r["deposited_skeleton"]],
          "chosen": chosen}
    d5 = {"any": any("alternative" in r for r in rows),
          "rows": [{"index": r["index"], "complexity": r["complexity"], "L": r["L"],
                    "skeleton": r["skeleton"], **r["alternative"]}
                   for r in rows if "alternative" in r]}
    cls = classify(d1, d2, d3, d4, d5, maxsize)
    return {
        "run": run_res["run"], "random_state": run_res["random_state"],
        "sample": run_res["sample"]["path"], "model_id": mid, "variable": var,
        "kinetic_class": eq_row["kinetic_class"], "deposited_rhs": deposited,
        "target_variance": var_y, "target_rows": n_rows, "front_size": len(front),
        "hof_matches_pysr_csv": csv_check,
        "D1": d1,
        "D2": {k: d2[k] for k in ("complexity", "form", "tree", "maxsize", "within_maxsize",
                                  "is_upper_bound")},
        "D3": d3, "D4": d4, "D5": d5,
        "class": cls["class"], "conditions_met": cls["conditions_met"], "reason": cls["reason"],
        "checks": {"loss_recheck": loss_recheck, "complexity_check": complexity_check},
        "front": [{k: r.get(k) for k in ("index", "complexity", "L", "L_recomputed", "skeleton",
                                          "deposited_skeleton", "error")} for r in rows],
    }


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def verify_manifest() -> dict:
    proc = subprocess.run([sys.executable, "-B", str(VERIFY_MANIFEST)], cwd=REPO_ROOT,
                          capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    match = re.search(r"manifest_hash ([0-9a-f]{64})", proc.stdout)
    if proc.returncode != 0 or not match:
        sys.stderr.write(out + "\n")
        raise SystemExit(f"data/verify_manifest.py exited {proc.returncode}")
    return {"exit_code": proc.returncode, "output": out, "manifest_hash": match.group(1)}


def _counts(rows: list[dict]) -> dict:
    out = {}
    for m in MECHANISMS:
        out[m] = {"overall": sum(r["class"] == m for r in rows),
                  **{c: sum(r["class"] == m and r["kinetic_class"] == c for r in rows)
                     for c in CLASSES}}
    out["total"] = {"overall": len(rows),
                    **{c: sum(r["kinetic_class"] == c for r in rows) for c in CLASSES}}
    return out


def _per_equation(rows: list[dict], runs: list[str], models: list[dict]) -> list[dict]:
    out = []
    for model in models:
        for eq in model["equations"]:
            mine = {r["run"]: r for r in rows
                    if r["model_id"] == model["model_id"] and r["variable"] == eq["variable"]}
            if not mine:
                continue
            per_run = [mine[run]["class"] if run in mine else "recovered" for run in runs]
            d2 = next(iter(mine.values()))["D2"]
            out.append({
                "model_id": model["model_id"], "variable": eq["variable"],
                "kinetic_class": eq["kinetic_class"],
                "runs_not_recovered": len(mine), "classes_per_run": per_run,
                "D2_complexity": d2["complexity"], "D2_form": d2["form"],
                "D2_within_maxsize": d2["within_maxsize"],
                "D1_verdicts": [mine[run]["D1"]["verdict"] if run in mine else None
                                for run in runs],
                "L_star_per_run": [mine[run]["D3"]["L_star"] if run in mine else None
                                   for run in runs],
                "F_le_per_run": [mine[run]["D3"]["F_le"] if run in mine else None
                                 for run in runs],
                "F_all_per_run": [mine[run]["D3"]["F_all"] if run in mine else None
                                  for run in runs],
            })
    return out


def _g(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and v == math.inf:
        return "inf"
    return f"{v:.2e}"


def text_report(res: dict) -> str:
    lines = [
        f"Gap diagnostics v0: config {res['config']}, rule {res['rule']}",
        f"command: {res['command']}",
        f"data/verify_manifest.py: exit code {res['verify_manifest']['exit_code']}; "
        f"{res['verify_manifest']['output']}",
        f"manifest_hash {res['manifest_hash']} (score file: {res['score_manifest_hash']})",
        f"maxsize {res['maxsize']}; operators {' '.join(res['binary_operators'])} (no unary); "
        f"timeout_in_seconds {res['timeout_in_seconds']}",
        f"runs: {', '.join(res['runs'])}",
        f"(run, equation) pairs not recovered under {res['rule']}: {len(res['rows'])} "
        f"(mass_action {res['counts']['total']['mass_action']}, saturating "
        f"{res['counts']['total']['saturating']})",
        f"{M292} rows: " + "; ".join(res["note_292"]),
        "",
        "L = loss / var(y). D2 is an upper bound on the minimum complexity. FLOOR = 1e-20.",
        "Class rule (first match): " + " | ".join(CLASS_RULE),
        "",
        "Per (run, equation):",
        f"{'run':<5} {'equation':<32} {'kin':<4} {'D1':<5} {'D2':>3} {'L_dep':>9} {'L_refit':>9} "
        f"{'F_le':>9} {'c':>3} {'F_all':>9} {'c':>3} {'D4 dep rows':<16} {'chosen':<12} "
        f"{'D5':<10} class",
    ]
    for r in res["rows"]:
        run = "rs" + str(r["random_state"])
        d3, d4, d5 = r["D3"], r["D4"], r["D5"]
        dep = ",".join(f"{x['complexity']}" + ("*" if x["at_floor"] else "")
                       for x in d4["deposited_skeleton_rows"]) or "-"
        ch = d4["chosen"]
        chosen = f"{ch['complexity']}/{'fl' if ch['branch'] == 'floor' else 'fb'}"
        alt = ",".join(f"{x['complexity']}{'n' if x['negligible_terms_only'] else 'd'}"
                       for x in d5["rows"]) or "-"
        lines.append(
            f"{run:<5} {r['model_id'] + ':' + r['variable']:<32} "
            f"{'MA' if r['kinetic_class'] == 'mass_action' else 'SAT':<4} "
            f"{'id' if r['D1']['verdict'] == 'identifiable' else 'NOT':<5} "
            f"{r['D2']['complexity']:>3} {_g(d3['L_dep']):>9} {_g(d3['L_refit']):>9} "
            f"{_g(d3['F_le']):>9} {str(d3['F_le_complexity'] or '-'):>3} {_g(d3['F_all']):>9} "
            f"{d3['F_all_complexity']:>3} {dep:<16} {chosen:<12} {alt:<10} {r['class']}")
    lines += [
        "",
        "Columns: D2 = complexity of the smallest form found; F_le = lowest front L at complexity"
        " <= D2 (c its complexity); F_all = lowest front L (c its complexity); D4 dep rows ="
        " complexities of front rows with the deposited skeleton (* = L <= FLOOR); chosen ="
        " complexity of the rule's row / fl floor branch, fb pysr_best fallback; D5 = complexities"
        " of different-skeleton rows with L <= FLOOR (n = negligible terms only, d = different"
        " function).",
        "",
        "Per equation across runs (classes per run in run order; 'recovered' = recovered):",
        f"{'equation':<32} {'kin':<4} {'D2':>3} {'form':<22} {'n':>2}  classes",
    ]
    for p in res["per_equation"]:
        lines.append(f"{p['model_id'] + ':' + p['variable']:<32} "
                     f"{'MA' if p['kinetic_class'] == 'mass_action' else 'SAT':<4} "
                     f"{p['D2_complexity']:>3} {p['D2_form']:<22} {p['runs_not_recovered']:>2}  "
                     f"{' / '.join(p['classes_per_run'])}")
    lines += ["", "Counts per class x kinetic class ((run, equation) pairs):",
              f"{'class':<18} {'mass_action':>11} {'saturating':>10} {'overall':>7}"]
    for m in (*MECHANISMS, "total"):
        c = res["counts"][m]
        lines.append(f"{m:<18} {c['mass_action']:>11} {c['saturating']:>10} {c['overall']:>7}")
    d2s = res["d2_unrecovered_saturating"]
    lines += ["", "D2 of unrecovered saturating equations: "
              + ", ".join(f"{k}={v}" for k, v in d2s["values"].items()),
              f"  above 30: {d2s['above_30']}; above 50: {d2s['above_50']}; above maxsize "
              f"{res['maxsize']}: {d2s['above_maxsize']}",
              f"rows where L_star < F_le (deposited form below every front row at complexity <= "
              f"D2): {res['n_deposited_below_front_le']} of {len(res['rows'])}",
              "", "Checks: " + json.dumps(res["checks"])]
    return "\n".join(lines) + "\n"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m srcontrol.gap_report", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Pooled mode: python -m srcontrol.gap_report --pooled-score <pooled_score.json> "
               "--out <path under runs/> computes D1-D5 and the class for every (pool, equation) "
               "that srcontrol.pooled_score leaves unrecovered (verdict_with false), on the pooled "
               "front rebuilt from the member runs; implemented in srcontrol.pooled_gap, stated in "
               "docs/gap_report.md.")
    parser.add_argument("--score", help="score.json written by srcontrol.score (required unless "
                                        "--pooled-score)")
    parser.add_argument("--config", help="config name (e.g. c4) (required unless --pooled-score)")
    parser.add_argument("--rule", choices=sorted(RULES),
                        help="selection rule (required unless --pooled-score)")
    parser.add_argument("--pooled-score", dest="pooled_score",
                        help="pooled_score.json written by srcontrol.pooled_score (pooled mode; "
                             "excludes --score, --config, --rule)")
    parser.add_argument("--out", required=True, help="output JSON under runs/")
    parser.add_argument("--thresholds", default=None,
                        help="pooled mode only, noise and derivative-estimator levels: target_error.json "
                             "written by srcontrol.perturb_target_error; FLOOR_L and TAU_L per "
                             "(sample, equation) replace FLOOR and TAU_DETECT (docs/gap_report.md, "
                             "section Level thresholds). Omitted: FLOOR and TAU_DETECT, "
                             "outputs unchanged.")
    parser.add_argument("--thresholds-key-by-seed", dest="thresholds_key_by_seed",
                        action="store_true",
                        help="requires --thresholds. Find a pair's entry by the analysed sample's "
                             "root seed (the 'seed' field of its meta.json) instead of by sample "
                             "path, which is what applying a frozen control's target_error.json to "
                             "another level requires. Changes only which entry is found: no "
                             "threshold value and no class condition differs. Omitted (the "
                             "default): entries are found by sample path, outputs unchanged.")
    parser.add_argument("--level-target-error", dest="level_target_error", default=None,
                        help="requires --thresholds. Level floor: the ANALYSED "
                             "level's own target_error.json, read for the pair's own relative "
                             "target error e only. The at-floor test that decides class "
                             "conditions 1, 4, 5 and 6 becomes L_star <= max(FLOOR_C, e^2), with "
                             "FLOOR_C = max(1e-20, L_dep) from the --thresholds file (the k = 1 "
                             "form; its FLOOR_L is the k = 4 member); TAU stays TAU_L. Omitted "
                             "(the default): FLOOR_L as before, outputs unchanged.")
    parser.add_argument("--multiple-conditions", dest="multiple_conditions", action="store_true",
                        help="pooled mode only. Multiple-condition rule, both changes: (a) a pair "
                             "whose conditions hold two or more of the four mechanism conditions "
                             "(data-limited, selection, representational, search) is classed "
                             "inconclusive and carries the condition key "
                             "multiple_mechanism_conditions, instead of taking the first of them "
                             "in the rule order; conditions 1 and 2 keep their precedence and the "
                             "new key is an inconclusive condition too. (b) D1 records, for every "
                             "term it finds not identifiable, that term's distinguishability and "
                             "detectability including non-finite values, and the tolerances they "
                             "were compared against, alongside the existing minima. No threshold "
                             "and no diagnostic changes. Omitted (the default): outputs unchanged.")
    args = parser.parse_args(argv)
    if args.thresholds is not None and args.pooled_score is None:
        parser.error("--thresholds requires --pooled-score")
    if args.multiple_conditions and args.pooled_score is None:
        parser.error("--multiple-conditions requires --pooled-score")
    if args.thresholds_key_by_seed and args.thresholds is None:
        parser.error("--thresholds-key-by-seed requires --thresholds")
    if args.level_target_error is not None and args.thresholds is None:
        parser.error("--level-target-error requires --thresholds")
    if args.pooled_score is not None:
        given = [f"--{k}" for k in ("score", "config", "rule") if getattr(args, k) is not None]
        if given:
            parser.error(f"--pooled-score excludes {', '.join(given)}")
    else:
        missing = [f"--{k}" for k in ("score", "config", "rule") if getattr(args, k) is None]
        if missing:
            parser.error(f"the following arguments are required: {', '.join(missing)} "
                         "(or --pooled-score)")
    out = (Path(args.out) if Path(args.out).is_absolute() else Path.cwd() / args.out).resolve()
    if RUNS_DIR.resolve() not in out.parents:
        parser.error(f"--out must be under {RUNS_DIR}")
    if args.pooled_score is not None:
        from srcontrol.pooled_gap import run_pooled
        if args.thresholds is None:
            return run_pooled(args.pooled_score, args.out, out,
                              multiple_conditions=args.multiple_conditions)
        return run_pooled(args.pooled_score, args.out, out, thresholds_arg=args.thresholds,
                          thresholds_key_by_seed=args.thresholds_key_by_seed,
                          level_target_error_arg=args.level_target_error,
                          multiple_conditions=args.multiple_conditions)
    t_start = time.time()

    vm = verify_manifest()
    score = json.loads(Path(args.score).read_text())
    if score["manifest_hash"] != vm["manifest_hash"]:
        raise SystemExit(f"score file manifest_hash {score['manifest_hash']} differs from data/ "
                         f"{vm['manifest_hash']}")
    runs = [r for r in score["runs"] if r["config"]["name"] == args.config]
    if not runs:
        raise SystemExit(f"no runs of config {args.config} in {args.score}")
    models = {m["model_id"]: m for m in json.loads(MODELS_PATH.read_text())["models"]
              if m["stratum"] == "A"}

    maxsizes, timeouts, operators, notes_292 = set(), set(), set(), []
    caches: dict = {"d1": {}, "d2": {}, "d3": {}}
    rows = []
    for run_res in runs:
        run = REPO_ROOT / run_res["run"]
        meta = json.loads((run / "run_meta.json").read_text())
        if meta["manifest_hash"] != vm["manifest_hash"]:
            raise SystemExit(f"{run_res['run']}: fit manifest_hash differs from data/")
        params = meta["pysr_params_used"]
        for key in ("binary_operators", "unary_operators", "complexity_of_operators",
                    "complexity_of_constants", "complexity_of_variables"):
            if key in params:
                raise SystemExit(f"{run_res['run']}: pysr_params sets {key}; the D2 node count "
                                 "assumes PySR defaults")
        maxsize = int(params.get("maxsize", PYSR_DEFAULT_MAXSIZE))
        maxsizes.add(maxsize)
        timeouts.add(params.get("timeout_in_seconds"))
        operators.add(tuple(PYSR_DEFAULT_BINARY))
        sample_dir = _sample_dir(meta)
        pm = meta["sample"]["per_model"].get(M292, {})
        notes_292.append(f"{run_res['run'].split('/')[-1]}: {pm.get('replicates')} replicates x "
                         f"{meta['sample']['M']} times = "
                         f"{(pm.get('replicates') or 0) * meta['sample']['M']} rows, "
                         f"{pm.get('draws')} draws, {pm.get('failures')} failures")
        for eq_row in run_res["equations"]:
            if eq_row["rules"][args.rule]["verdict"]:
                continue
            t0 = time.time()
            r = analyse(run_res, eq_row, models[eq_row["model_id"]], sample_dir, maxsize,
                        args.rule, caches)
            r["wall_s"] = time.time() - t0
            rows.append(r)
            print(f"{run_res['run'].split('/')[-1]} {r['model_id']}:{r['variable']} "
                  f"D2 {r['D2']['complexity']} class {r['class']} ({r['wall_s']:.1f} s)",
                  flush=True)
    if len(maxsizes) != 1:
        raise SystemExit(f"runs of {args.config} differ in maxsize: {maxsizes}")
    maxsize = maxsizes.pop()

    run_names = [r["run"] for r in runs]
    sat = {}
    for r in rows:
        if r["kinetic_class"] == "saturating":
            sat[f"{r['model_id']}:{r['variable']}"] = r["D2"]["complexity"]
    sat = dict(sorted(sat.items()))
    lr = [r["checks"]["loss_recheck"]["max_rel_diff"] for r in rows
          if r["checks"]["loss_recheck"]["max_rel_diff"] is not None]
    cc = [r["checks"]["complexity_check"] for r in rows]
    result = {
        "command": " ".join(["python -m srcontrol.gap_report", "--score", args.score,
                             "--config", args.config, "--rule", args.rule, "--out", args.out]),
        "manifest_hash": vm["manifest_hash"],
        "verify_manifest": {"exit_code": vm["exit_code"], "output": vm["output"]},
        "score_file": _rel(Path(args.score)),
        "score_manifest_hash": score["manifest_hash"],
        "config": args.config,
        "rule": args.rule,
        "rule_text": score["rules"].get(args.rule),
        "maxsize": maxsize,
        "timeout_in_seconds": sorted(timeouts, key=str)[0] if len(timeouts) == 1 else
        sorted(timeouts, key=str),
        "binary_operators": list(operators.pop()),
        "floor": FLOOR,
        "tau_detect": TAU_DETECT,
        "definition": "docs/gap_report.md",
        "class_rule": CLASS_RULE,
        "d2_note": "D2 is the smallest node count over the forms listed in the module docstring; "
                   "it is an upper bound on the minimum PySR complexity of deposited_rhs",
        "runs": run_names,
        "note_292": notes_292,
        "counts": _counts(rows),
        "counts_per_run": {run: _counts([r for r in rows if r["run"] == run])
                           for run in run_names},
        "d2_unrecovered_saturating": {
            "values": sat,
            "above_30": sum(v > 30 for v in sat.values()),
            "above_50": sum(v > 50 for v in sat.values()),
            "above_maxsize": sum(v > maxsize for v in sat.values()),
            "range": [min(sat.values()), max(sat.values())] if sat else None,
        },
        "n_deposited_below_front_le": sum(r["D3"]["deposited_below_front_le"] for r in rows),
        "checks": {
            "hof_matches_pysr_csv": sum(1 for r in rows if r["hof_matches_pysr_csv"]),
            "rows": len(rows),
            "loss_recheck_max_rel_diff_over_rows_with_L_gt_1e-12": max(lr) if lr else None,
            "front_rows_printed_nodes_equal_pysr_complexity":
                f"{sum(c['printed_nodes_equal_pysr_complexity'] for c in cc)}/"
                f"{sum(c['rows'] for c in cc)}",
        },
        "per_equation": _per_equation(rows, run_names, list(models.values())),
        "d2_forms": {f"{k[0]}:{k[1]}": v["forms"] for k, v in caches["d2"].items()},
        "wall_s": None,
        "rows": rows,
    }
    result["wall_s"] = time.time() - t_start
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=2) + "\n")
    txt = out.with_suffix(".txt")
    txt.write_text(text_report(result))
    print(f"manifest_hash {vm['manifest_hash']}")
    print(f"wrote {_rel(out)} and {_rel(txt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
