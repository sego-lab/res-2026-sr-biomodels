"""Skeleton scorer: the README.md "reference point" rule, with a monic denominator.

    .venv/bin/python -m srcontrol.recovery --self-check

skeleton(e):
  1. parse e with sympy, rationals exact
  2. together(e) then cancel(e)  -- one numerator over one denominator
  3. expand numerator and denominator separately
     divide numerator and denominator by the coefficient of the
     denominator's leading term; that term keeps coefficient 1 and receives no parameter
  4. collect additive terms of each; split every term into (numeric coefficient) * (remainder)
  5. replace every numeric coefficient, and every numeric constant appearing as an additive
     term inside a denominator, with a fresh parameter symbol
  6. canonicalize: sort terms by (total degree, sorted variable tuple, printed remainder);
     rename parameters p1..pn in that order

recovered(candidate, deposited) <=> skeleton(candidate) == skeleton(deposited)

Interpretation choices (the rule does not fix them):
- Sort direction. Terms are listed and numbered in descending key order, numerator first, then
  denominator. This reproduces the README worked example exactly:
  (p1*C*X + p2*C**2 + p3*C + p4) / (C + p5). The leading denominator term is the term with the
  largest key; ascending and descending order agree on which term that is.
- Coefficient. The coefficient of a term is its factor independent of every symbol in the
  expression (sympy as_independent), including its sign. Numbers inside function arguments
  (for example the 2 in exp(2*x)) belong to the remainder.
- Total degree. Sum of the numeric exponents of symbol factors of the remainder; any other
  factor contributes 0 and is ordered by the printed remainder.
- Floats. A float literal is converted to the rational with the same decimal expansion
  (the shortest round-trip decimal for a sympy Float given as an expression).

Scoring uses sympy alone.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence, Union

import sympy
from sympy.parsing.sympy_parser import parse_expr, rationalize, standard_transformations

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = REPO_ROOT / "data" / "models.json"
VERIFY_MANIFEST = REPO_ROOT / "data" / "verify_manifest.py"
SELF_CHECK_PATH = REPO_ROOT / "runs" / "recovery-self-check" / "self_check.json"

_TRANSFORMATIONS = standard_transformations + (rationalize,)

ExprLike = Union[str, sympy.Expr, int, float]
VariableLike = Union[str, sympy.Symbol]


# ---------------------------------------------------------------------------------------------
# Parsing (step 1)
# ---------------------------------------------------------------------------------------------


def symbol_table(variables: Iterable[VariableLike]) -> dict[str, sympy.Symbol]:
    """Plain symbols for the model's species names, so that Q, S, N, E, I are not sympy built-ins."""
    names = [v.name if isinstance(v, sympy.Symbol) else str(v) for v in variables]
    return {name: sympy.Symbol(name) for name in names}


def _rationalize_floats(expr: sympy.Expr) -> sympy.Expr:
    floats = expr.atoms(sympy.Float)
    if not floats:
        return expr
    return expr.xreplace({f: sympy.Rational(repr(float(f))) for f in floats})


def parse(e: ExprLike, variables: Iterable[VariableLike]) -> sympy.Expr:
    """Step 1: parse with an explicit symbol table; float literals become exact rationals."""
    table = symbol_table(variables)
    if isinstance(e, str):
        expr = parse_expr(e, local_dict=dict(table), transformations=_TRANSFORMATIONS)
    else:
        expr = sympy.sympify(e)
        rename = {s: table[s.name] for s in expr.free_symbols if s.name in table}
        expr = expr.xreplace(rename)
    return _rationalize_floats(sympy.sympify(expr))


# ---------------------------------------------------------------------------------------------
# Skeleton (steps 2-6)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Term:
    coefficient: sympy.Expr  # numeric factor, sign included
    remainder: sympy.Expr    # symbolic factor; 1 for a constant term

    @property
    def key(self) -> tuple:
        return canonical_key(self.remainder)


def _number(value: sympy.Expr) -> Union[Fraction, float]:
    if value.is_Rational:
        return Fraction(int(value.p), int(value.q))
    return float(value)


def canonical_key(remainder: sympy.Expr) -> tuple:
    """(total degree, sorted variable tuple, printed remainder)."""
    degree: Union[Fraction, float] = Fraction(0)
    for base, exponent in remainder.as_powers_dict().items():
        if base.is_Symbol and exponent.is_number:
            degree += _number(exponent)
    variables = tuple(sorted(s.name for s in remainder.free_symbols))
    return (degree, variables, sympy.sstr(remainder))


def _terms(polynomial: sympy.Expr, symbols: set) -> list[Term]:
    """Step 4: additive terms, each split into numeric coefficient and symbolic remainder."""
    if polynomial == 0:
        return []
    terms = []
    for term in sympy.Add.make_args(polynomial):
        if not (term.free_symbols & symbols):
            terms.append(Term(term, sympy.Integer(1)))
            continue
        coefficient, remainder = term.as_independent(*sorted(symbols, key=str), as_Add=False)
        terms.append(Term(coefficient, remainder))
    # Step 6 order: descending key (see module docstring), largest key first.
    return sorted(terms, key=lambda t: t.key, reverse=True)


def _parameter_prefix(names: Iterable[str]) -> str:
    """'p', lengthened with underscores until no name has the form <prefix><digits>."""
    names = set(names)
    prefix = "p"
    while any(re.fullmatch(re.escape(prefix) + r"\d+", n) for n in names):
        prefix += "_"
    return prefix


@dataclass(frozen=True)
class CanonicalForm:
    """Post-step-3, monic form: numerator terms and denominator terms in canonical order.

    The first denominator term is the leading term; its coefficient is exactly 1. A pure-number
    denominator becomes 1 and `denominator` holds that single term.
    """

    numerator: tuple[Term, ...]
    denominator: tuple[Term, ...]
    symbols: frozenset

    @property
    def parameterized(self) -> tuple[Term, ...]:
        """Terms that receive a parameter, in p1..pn order."""
        return self.numerator + self.denominator[1:]

    def with_coefficients(self, values: Sequence[sympy.Expr]) -> sympy.Expr:
        """The canonical form with parameterized coefficients replaced by `values`, in order."""
        values = list(values)
        if len(values) != len(self.parameterized):
            raise ValueError(f"expected {len(self.parameterized)} values, got {len(values)}")
        n = len(self.numerator)
        numerator = sympy.Add(*[v * t.remainder for v, t in zip(values[:n], self.numerator)])
        lead = self.denominator[0].remainder
        denominator = lead + sympy.Add(
            *[v * t.remainder for v, t in zip(values[n:], self.denominator[1:])]
        )
        return numerator / denominator


def canonical_form(e: ExprLike, variables: Iterable[VariableLike]) -> CanonicalForm:
    """Steps 1-4 with the monic-denominator normalization."""
    variables = list(variables)
    expr = parse(e, variables)
    symbols = set(symbol_table(variables).values()) | expr.free_symbols
    numerator, denominator = sympy.fraction(sympy.cancel(sympy.together(expr)))   # step 2
    numerator, denominator = sympy.expand(numerator), sympy.expand(denominator)   # step 3
    denominator_terms = _terms(denominator, symbols)
    if not denominator_terms:
        raise ValueError(f"zero denominator in {e!r}")
    lead = denominator_terms[0].coefficient
    numerator = sympy.expand(numerator / lead)
    denominator = sympy.expand(denominator / lead)
    num_terms = _terms(numerator, symbols)
    den_terms = _terms(denominator, symbols)
    if den_terms[0].coefficient != 1:  # cannot happen; guards the monic invariant
        raise AssertionError(f"denominator not monic: {denominator}")
    return CanonicalForm(tuple(num_terms), tuple(den_terms), frozenset(symbols))


@dataclass(frozen=True, eq=False)
class Skeleton:
    """Skeleton of an expression and the coefficient values it replaced.

    text          canonical printed skeleton; two skeletons are equal iff their texts are equal
    expr          the skeleton as a sympy expression in parameter symbols p1..pn
    parameters    p1..pn
    coefficients  replaced values, same order as parameters (post-monic, exact where parsed exact)
    form          the canonical (post-step-3, monic) form the skeleton was read from
    """

    text: str
    expr: sympy.Expr
    parameters: tuple[sympy.Symbol, ...]
    coefficients: tuple[sympy.Expr, ...]
    form: CanonicalForm

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Skeleton) and self.text == other.text

    def __hash__(self) -> int:
        return hash(self.text)

    def __str__(self) -> str:
        return self.text


def skeleton(e: ExprLike, variables: Iterable[VariableLike]) -> Skeleton:
    """Skeleton of `e` (steps 1-6) together with the ordered coefficient values it replaced."""
    form = canonical_form(e, variables)
    prefix = _parameter_prefix(s.name for s in form.symbols)
    parameters = tuple(sympy.Symbol(f"{prefix}{i}") for i in range(1, len(form.parameterized) + 1))
    coefficients = tuple(t.coefficient for t in form.parameterized)

    def printed(p: sympy.Symbol | None, t: Term) -> str:
        if p is None:
            return sympy.sstr(t.remainder)
        return p.name if t.remainder == 1 else f"{p.name}*{sympy.sstr(t.remainder)}"

    n = len(form.numerator)
    num_parts = [printed(p, t) for p, t in zip(parameters[:n], form.numerator)]
    den_parts = [printed(None, form.denominator[0])] + [
        printed(p, t) for p, t in zip(parameters[n:], form.denominator[1:])
    ]
    num_text = " + ".join(num_parts) if num_parts else "0"
    if den_parts == ["1"]:
        text = num_text
    else:
        text = f"({num_text}) / ({' + '.join(den_parts)})"
    expr = form.with_coefficients(parameters)
    return Skeleton(text, expr, parameters, coefficients, form)


# ---------------------------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CoefficientError:
    """Per-parameter relative error |c_i - d_i| / |d_i| in canonical order, with max and median."""

    relative: tuple[float, ...]
    max: float | None
    median: float | None


@dataclass(frozen=True)
class Recovery:
    recovered: bool
    candidate: Skeleton
    deposited: Skeleton
    coefficient_error: CoefficientError | None  # set only when recovered; never part of the verdict


def coefficient_error(candidate: Skeleton, deposited: Skeleton) -> CoefficientError:
    if candidate != deposited:
        raise ValueError("coefficient error is defined only for equal skeletons")
    relative = tuple(
        float(sympy.Abs(c - d) / sympy.Abs(d))
        for c, d in zip(candidate.coefficients, deposited.coefficients)
    )
    if not relative:
        return CoefficientError((), None, None)
    return CoefficientError(relative, max(relative), float(statistics.median(relative)))


def recovered(candidate: ExprLike, deposited: ExprLike, variables: Iterable[VariableLike]) -> Recovery:
    """Verdict skeleton(candidate) == skeleton(deposited); coefficient error when recovered."""
    variables = list(variables)
    cand = skeleton(candidate, variables)
    dep = skeleton(deposited, variables)
    verdict = cand == dep
    return Recovery(verdict, cand, dep, coefficient_error(cand, dep) if verdict else None)


# ---------------------------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------------------------

PERTURBATION_RULE = (
    "f_i (i = 0-based parameter index in canonical order) = 1 + (i+1)/10 for even i; "
    "max(1 - (i+1)/20, 1/10) for odd i. Applied to the deposited canonical (post-step-3, monic) "
    "form; the perturbed copy is written as a string with float coefficients (repr of the exact "
    "product c_i*f_i) and parsed like a candidate."
)


def perturbation_factor(i: int) -> sympy.Rational:
    """Deterministic, never 1, never 0."""
    if i % 2 == 0:
        return 1 + sympy.Rational(i + 1, 10)
    return max(1 - sympy.Rational(i + 1, 20), sympy.Rational(1, 10))


def _float_text(value: sympy.Expr) -> str:
    return repr(float(value))


def perturbed_copy(form: CanonicalForm) -> tuple[str, tuple[sympy.Rational, ...]]:
    """Candidate-style string for the canonical form with coefficient c_i replaced by c_i*f_i."""
    factors = tuple(perturbation_factor(i) for i in range(len(form.parameterized)))

    def part(value: sympy.Expr | None, t: Term) -> str:
        rem = sympy.sstr(t.remainder)
        if value is None:
            return rem
        return _float_text(value) if t.remainder == 1 else f"{_float_text(value)}*{rem}"

    n = len(form.numerator)
    scaled = [t.coefficient * f for t, f in zip(form.parameterized, factors)]
    num = " + ".join(part(v, t) for v, t in zip(scaled[:n], form.numerator)) or "0"
    den = " + ".join(
        [part(None, form.denominator[0])]
        + [part(v, t) for v, t in zip(scaled[n:], form.denominator[1:])]
    )
    return f"({num})/({den})", factors


def cancelled_factor(e: ExprLike, variables: Sequence[VariableLike]) -> str:
    """Polynomial gcd (over Q) of together(e)'s numerator and denominator: what cancel removes
    beyond numeric content. '1' means cancel removed no polynomial factor."""
    expr = parse(e, variables)
    gens = sorted(set(symbol_table(variables).values()) | expr.free_symbols, key=str)
    numerator, denominator = sympy.fraction(sympy.together(expr))
    g = sympy.gcd(sympy.Poly(sympy.expand(numerator), *gens),
                  sympy.Poly(sympy.expand(denominator), *gens))
    return sympy.sstr(g.monic().as_expr())


def _manifest_hash() -> str:
    proc = subprocess.run(
        [sys.executable, "-B", str(VERIFY_MANIFEST)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"data/verify_manifest.py exited {proc.returncode}")
    match = re.search(r"manifest_hash ([0-9a-f]{64})", proc.stdout)
    if not match:
        raise SystemExit(f"no manifest_hash in verify_manifest output: {proc.stdout!r}")
    return match.group(1)


def _exact(values: Iterable[sympy.Expr]) -> list[str]:
    return [sympy.sstr(v) for v in values]


def self_check(out_path: Path = SELF_CHECK_PATH) -> dict:
    manifest_hash = _manifest_hash()
    models = json.loads(MODELS_PATH.read_text())["models"]
    stratum_a = [m for m in models if m["stratum"] == "A"]

    rows = []
    for model in stratum_a:
        species = model["dynamic_species"]
        for eq in model["equations"]:
            deposited = eq["deposited_rhs"]
            dep = skeleton(deposited, species)
            perturbed_rhs, factors = perturbed_copy(dep.form)
            vs_perturbed = recovered(perturbed_rhs, deposited, species)
            vs_self = recovered(deposited, deposited, species)
            reasons = []
            if not vs_perturbed.recovered:
                reasons.append("perturbed-copy skeleton differs from deposited skeleton")
            if not vs_self.recovered:
                reasons.append("deposited skeleton differs from itself")
            err = vs_perturbed.coefficient_error
            rows.append({
                "model_id": model["model_id"],
                "variable": eq["variable"],
                "kinetic_class": eq["kinetic_class"],
                "deposited_rhs": deposited,
                "deposited_skeleton": dep.text,
                "n_parameters": len(dep.parameters),
                "deposited_coefficients": _exact(dep.coefficients),
                "cancel_removed_polynomial_factor": cancelled_factor(deposited, species),
                "perturbation_factors": _exact(factors),
                "perturbed_rhs": perturbed_rhs,
                "perturbed_skeleton": vs_perturbed.candidate.text,
                "recovered": vs_perturbed.recovered,
                "coefficient_error": None if err is None else {
                    "relative": list(err.relative), "max": err.max, "median": err.median,
                },
                "self_skeleton": vs_self.candidate.text,
                "self_recovered": vs_self.recovered,
                "not_recovered_reason": "; ".join(reasons) or None,
            })

    counts = {}
    for row in rows:
        counts[row["kinetic_class"]] = counts.get(row["kinetic_class"], 0) + 1
    if len(rows) != 38 or counts != {"mass_action": 22, "saturating": 16}:
        raise SystemExit(f"expected 38 stratum A equations (22 mass_action, 16 saturating); "
                         f"found {len(rows)} {counts}")

    by_text: dict[str, list[str]] = {}
    for row in rows:
        by_text.setdefault(row["deposited_skeleton"], []).append(
            f"{row['model_id']}:{row['variable']}")
    identical = [{"skeleton": t, "equations": eqs} for t, eqs in by_text.items() if len(eqs) > 1]

    n_rec = sum(r["recovered"] for r in rows)
    n_self = sum(r["self_recovered"] for r in rows)
    result = {
        "command": ".venv/bin/python -m srcontrol.recovery --self-check",
        "manifest_hash": manifest_hash,
        "n_equations": len(rows),
        "recovered_count": n_rec,
        "self_recovered_count": n_self,
        "not_recovered": [
            {"model_id": r["model_id"], "variable": r["variable"],
             "reason": r["not_recovered_reason"]}
            for r in rows if not (r["recovered"] and r["self_recovered"])
        ],
        "identical_deposited_skeletons": identical,
        "equations_with_cancelled_polynomial_factor": [
            f"{r['model_id']}:{r['variable']}" for r in rows
            if r["cancel_removed_polynomial_factor"] != "1"
        ],
        "perturbation_rule": PERTURBATION_RULE,
        "equations": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.recovery", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true",
                        help="score the 38 stratum A equations against perturbed copies")
    args = parser.parse_args(argv)
    if not args.self_check:
        parser.print_help()
        return 2
    result = self_check()
    print(f"manifest_hash {result['manifest_hash']}")
    print(f"recovered {result['recovered_count']}/{result['n_equations']} "
          f"(perturbed copy vs deposited)")
    print(f"self-recovered {result['self_recovered_count']}/{result['n_equations']} "
          f"(deposited vs itself)")
    for item in result["not_recovered"]:
        print(f"not recovered: {item['model_id']} {item['variable']}: {item['reason']}")
    print(f"wrote {SELF_CHECK_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
