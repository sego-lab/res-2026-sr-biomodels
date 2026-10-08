"""perturb-c BioModels replacement candidate list.

Pool: the 79 set_01 models with dynamic-screen verdict pass
(res-2026-symb-regr/set_01/analysis/selection/candidates_dynamic.csv), minus the 20 stratum A and B
models of data/models.json. Each model is read from set_01's cached SBML (_cache/<id>.xml, read-only;
no network, nothing retrieved, nothing written to runs/perturb-c/models/).

Per model, from the SBML with libsbml:
  - ODE-only: no events, no algebraic rules, no delay() in any math.
  - dynamic variables: species that are neither boundary nor constant, have no assignment rule, and
    change through a reaction or a rate rule; parameters with a rate rule are counted with them.
  - right-hand side: d[S]/dt = sum_r (net stoichiometry) * kinetic law / compartment size (amount
    species with hasOnlySubstanceUnits: no division), rate rules as written; function definitions
    inlined, local parameters, global constants, compartment sizes, boundary/constant species and
    initial assignments substituted by value, assignment rules substituted to a fixed point.
    Closable when the free symbols of every right-hand side are dynamic variables only (no time,
    no unresolved symbol) and only + - * / and integer powers remain.
  - zero-IC flag: a dynamic variable whose nominal initial value is exactly 0.
  - kinetic class: saturating iff a dynamic variable is a free symbol of the
    denominator of cancel(together(rhs)).
  - node count, counted as PySR counts complexity under c13 (binary + - * / only, each constant or
    variable one node, x**k as k-1 multiplications, a negative constant one node, a negated term
    written as a subtraction, a numeric coefficient folded to one constant, a sum factor divided by
    the coefficient of one of its terms where that is shorter): node_count on sympy.expand of the
    SBML-derived right-hand side, the form of data/models.json deposited_rhs (node_count of
    expand(derived) equals that of deposited_rhs on all 69 equations of the 20 data models, and
    reproduces data/models.json node_count except where x**k with k >= 3 is costed as k-1
    multiplications or a shorter sum normalization is found; 865 B = 35, 1023 Immune_cells = 37);
    node_count_as_derived on the SBML-derived form before expansion; node_count_monic on the monic
    canonical form of srcontrol.recovery (README skeleton rule with monic-denominator
    normalization); node_count_min the least of the three (an upper bound on the least complexity
    of a tree with the deposited skeleton). Qualification uses node_count; qualification on
    node_count_min is reported alongside.
  - set_01 horizon and basis (candidates_dynamic.csv); set_01 pilot recovery: per equation from
    pilot_scores.csv (sigma_form_recovered and package_form_recovered) where present, otherwise
    the model-level n_form_recovered of pilots.csv.
A model qualifies when it passes the structural filters, every equation has node_count <= 30, and
it has at least one saturating equation.

    .venv/bin/python -m srcontrol.perturb_c_biomodels_list
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import libsbml
import sympy

from srcontrol.recovery import canonical_form, parse

ROOT = Path(__file__).resolve().parents[1]
SET01 = Path("/Users/timothy.sego/PycharmProjects/res-2026-symb-regr/set_01/analysis/selection")
OUT = ROOT / "runs/perturb-c/control/biomodels-candidates"
MAXSIZE = 30
TIME = sympy.Symbol("__time__")
# False: c13 counting (no power operator; x**k is k-1 multiplications). True: data/models.json
# counting (x**k is three nodes), used only for the calibration record.
POW_OPERATOR = [False]


class Reject(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# MathML AST -> sympy
# ---------------------------------------------------------------------------------------------

def ast_to_sympy(node, fdefs: dict, local: dict | None = None) -> sympy.Expr:
    t = node.getType()
    kids = [node.getChild(i) for i in range(node.getNumChildren())]
    rec = lambda k: ast_to_sympy(k, fdefs, local)  # noqa: E731
    if t == libsbml.AST_INTEGER:
        return sympy.Integer(node.getInteger())
    if t in (libsbml.AST_REAL, libsbml.AST_REAL_E):
        v = node.getReal()
        if not math.isfinite(v):
            raise Reject("non-finite constant in math")
        return sympy.Rational(repr(float(v)))
    if t == libsbml.AST_RATIONAL:
        return sympy.Rational(node.getNumerator(), node.getDenominator())
    if t == libsbml.AST_NAME:
        name = node.getName()
        if local is not None and name in local:
            return local[name]
        return sympy.Symbol(name)
    if t == libsbml.AST_NAME_TIME:
        return TIME
    if t == libsbml.AST_PLUS:
        return sympy.Add(*[rec(k) for k in kids]) if kids else sympy.Integer(0)
    if t == libsbml.AST_TIMES:
        return sympy.Mul(*[rec(k) for k in kids]) if kids else sympy.Integer(1)
    if t == libsbml.AST_MINUS:
        return -rec(kids[0]) if len(kids) == 1 else rec(kids[0]) - rec(kids[1])
    if t == libsbml.AST_DIVIDE:
        return rec(kids[0]) / rec(kids[1])
    if t in (libsbml.AST_POWER, libsbml.AST_FUNCTION_POWER):
        return rec(kids[0]) ** rec(kids[1])
    if t == libsbml.AST_FUNCTION_ROOT:
        if len(kids) == 1:
            return sympy.sqrt(rec(kids[0]))
        return rec(kids[1]) ** (1 / rec(kids[0]))
    if t == libsbml.AST_FUNCTION:
        name = node.getName()
        if name not in fdefs:
            raise Reject(f"unknown function {name}")
        args, body = fdefs[name]
        vals = [rec(k) for k in kids]
        return ast_to_sympy(body, fdefs, dict(zip(args, vals)))
    if t == libsbml.AST_FUNCTION_DELAY:
        raise Reject("delay")
    if t == libsbml.AST_CONSTANT_E:
        return sympy.E
    if t == libsbml.AST_CONSTANT_PI:
        return sympy.pi
    simple = {libsbml.AST_FUNCTION_EXP: sympy.exp, libsbml.AST_FUNCTION_LN: sympy.log,
              libsbml.AST_FUNCTION_ABS: sympy.Abs, libsbml.AST_FUNCTION_TANH: sympy.tanh,
              libsbml.AST_FUNCTION_SIN: sympy.sin, libsbml.AST_FUNCTION_COS: sympy.cos}
    if t in simple:
        return simple[t](rec(kids[0]))
    if t == libsbml.AST_FUNCTION_LOG:
        return sympy.log(rec(kids[1]), rec(kids[0])) if len(kids) == 2 else sympy.log(rec(kids[0]), 10)
    raise Reject(f"unsupported math node {node.getName() or t}")


def _num(v: sympy.Expr) -> sympy.Rational:
    """A numeric value as the exact rational of its float64 repr."""
    return v if v.is_Rational else sympy.Rational(repr(float(v)))


def fold(e: sympy.Expr) -> sympy.Expr:
    """Replace every numeric non-rational subexpression (e.g. from sqrt in an initial assignment)
    by the rational of its float64 value."""
    if e.is_number:
        return _num(e)
    if not e.args:
        return e
    return e.func(*[fold(a) for a in e.args])


def function_defs(model) -> dict:
    out = {}
    for fd in model.getListOfFunctionDefinitions():
        out[fd.getId()] = ([fd.getArgument(i).getName() for i in range(fd.getNumArguments())],
                           fd.getBody())
    return out


def has_delay(model) -> bool:
    def walk(n):
        if n is None:
            return False
        if n.getType() == libsbml.AST_FUNCTION_DELAY:
            return True
        return any(walk(n.getChild(i)) for i in range(n.getNumChildren()))
    maths = [r.getMath() for r in model.getListOfRules()]
    maths += [r.getKineticLaw().getMath() for r in model.getListOfReactions() if r.isSetKineticLaw()]
    maths += [fd.getBody() for fd in model.getListOfFunctionDefinitions()]
    maths += [ia.getMath() for ia in model.getListOfInitialAssignments()]
    return any(walk(m) for m in maths)


# ---------------------------------------------------------------------------------------------
# SBML -> closed right-hand side
# ---------------------------------------------------------------------------------------------

def derive(path: Path) -> dict:
    doc = libsbml.readSBMLFromFile(str(path))
    model = doc.getModel()
    if model is None:
        raise Reject("SBML has no model")
    if model.getNumEvents():
        raise Reject(f"events ({model.getNumEvents()})")
    rules = list(model.getListOfRules())
    if any(r.isAlgebraic() for r in rules):
        raise Reject("algebraic rule")
    if has_delay(model):
        raise Reject("delay")
    fdefs = function_defs(model)
    assign = {r.getVariable(): ast_to_sympy(r.getMath(), fdefs) for r in rules if r.isAssignment()}
    rate = {r.getVariable(): ast_to_sympy(r.getMath(), fdefs) for r in rules if r.isRate()}
    comps = {c.getId(): c for c in model.getListOfCompartments()}
    if any(c in rate for c in comps):
        raise Reject("compartment with a rate rule")

    # nominal values of everything that can carry one
    values: dict[str, sympy.Expr] = {}
    for c in comps.values():
        values[c.getId()] = sympy.Rational(repr(float(c.getSize()))) if c.isSetSize() else None
    for p in model.getListOfParameters():
        values[p.getId()] = sympy.Rational(repr(float(p.getValue()))) if p.isSetValue() else None
    species = {s.getId(): s for s in model.getListOfSpecies()}
    for sid, s in species.items():
        if s.isSetInitialConcentration():
            v = sympy.Rational(repr(float(s.getInitialConcentration())))
            values[sid] = v * values[s.getCompartment()] if s.getHasOnlySubstanceUnits() else v
        elif s.isSetInitialAmount():
            v = sympy.Rational(repr(float(s.getInitialAmount())))
            values[sid] = v if s.getHasOnlySubstanceUnits() else v / values[s.getCompartment()]
        else:
            values[sid] = None
    for r in model.getListOfReactions():
        for ref in list(r.getListOfReactants()) + list(r.getListOfProducts()):
            if ref.isSetId() and ref.getId():
                values[ref.getId()] = sympy.Rational(repr(float(ref.getStoichiometry())))
    ia = {a.getSymbol(): ast_to_sympy(a.getMath(), fdefs) for a in model.getListOfInitialAssignments()}
    for _ in range(50):  # initial assignments may reference each other and assignment rules
        changed = False
        for k, e in list(ia.items()) + [(k, e) for k, e in assign.items() if values.get(k) is None]:
            subs = {sympy.Symbol(n): v for n, v in values.items() if v is not None}
            ev = e.xreplace(subs)
            if not ev.free_symbols and values.get(k) != ev:
                values[k] = _num(ev)
                changed = True
        if not changed:
            break

    # dynamic variables
    in_reactions = set()
    for r in model.getListOfReactions():
        for ref in list(r.getListOfReactants()) + list(r.getListOfProducts()):
            in_reactions.add(ref.getSpecies())
    dyn = [sid for sid, s in species.items()
           if not s.getBoundaryCondition() and not s.getConstant() and sid not in assign
           and (sid in in_reactions or sid in rate)]
    dyn += [p.getId() for p in model.getListOfParameters() if p.getId() in rate]
    dyn_syms = {sympy.Symbol(d) for d in dyn}

    rhs = {d: sympy.Integer(0) for d in dyn}
    for d in dyn:
        if d in rate:
            rhs[d] = rate[d]
    for r in model.getListOfReactions():
        if not r.isSetKineticLaw():
            raise Reject(f"reaction {r.getId()} without kinetic law")
        kl = r.getKineticLaw()
        local = {}
        for lp in list(kl.getListOfParameters()) + list(kl.getListOfLocalParameters()):
            local[lp.getId()] = sympy.Rational(repr(float(lp.getValue())))
        law = ast_to_sympy(kl.getMath(), fdefs, local)
        for sign, refs in ((-1, r.getListOfReactants()), (1, r.getListOfProducts())):
            for ref in refs:
                sid = ref.getSpecies()
                if sid not in rhs or sid in rate:
                    continue
                if ref.isSetStoichiometryMath():
                    st = ast_to_sympy(ref.getStoichiometryMath().getMath(), fdefs)
                elif ref.isSetId() and ref.getId() and (ref.getId() in assign or ref.getId() in rate):
                    raise Reject("variable stoichiometry")
                else:
                    st = sympy.Rational(repr(float(ref.getStoichiometry()))) if ref.isSetStoichiometry() \
                        else sympy.Integer(1)
                s = species[sid]
                vol = sympy.Integer(1) if s.getHasOnlySubstanceUnits() else sympy.Symbol(s.getCompartment())
                rhs[sid] += sign * st * law / vol

    # substitute assignment rules to a fixed point, then nominal values of non-dynamic symbols
    asub = {sympy.Symbol(k): v for k, v in assign.items()}
    const = {sympy.Symbol(k): v for k, v in values.items()
             if v is not None and sympy.Symbol(k) not in dyn_syms and k not in assign}
    for d in dyn:
        e = rhs[d]
        for _ in range(100):
            e2 = e.xreplace(asub)
            if e2 == e:
                break
            e = e2
        else:
            raise Reject("assignment rules do not close (cycle)")
        rhs[d] = fold(e.xreplace(const))
    for d in dyn:
        free = rhs[d].free_symbols
        if TIME in free:
            raise Reject("right-hand side depends on time")
        extra = sorted(str(s) for s in free - dyn_syms)
        if extra:
            raise Reject(f"not closable: unresolved symbols {extra[:5]}")
    # identically zero right-hand sides: the variable is constant; substitute its value
    zero = [d for d in dyn if sympy.simplify(rhs[d]) == 0]
    if zero:
        zsub = {sympy.Symbol(d): values[d] for d in zero}
        dyn = [d for d in dyn if d not in zero]
        rhs = {d: rhs[d].xreplace(zsub) for d in dyn}
    for d in dyn:
        bad = [f for f in sympy.preorder_traversal(rhs[d])
               if isinstance(f, sympy.Function) or isinstance(f, (sympy.exp, sympy.log))
               or f in (sympy.E, sympy.pi)]
        if bad:
            raise Reject(f"non-rational right-hand side ({type(bad[0]).__name__})")
        for p in sympy.preorder_traversal(rhs[d]):
            if isinstance(p, sympy.Pow) and p.base.free_symbols and not p.exp.is_integer:
                raise Reject("non-integer power of a dynamic variable")
    return {"dynamic": dyn, "rhs": rhs, "zero_rhs_removed": zero,
            "initial": {d: (None if values.get(d) is None else float(values[d])) for d in dyn},
            "rate_rule_parameters": [d for d in dyn if d not in species]}


# ---------------------------------------------------------------------------------------------
# Node count (PySR default complexity, binary + - * /)
# ---------------------------------------------------------------------------------------------

def _normalize_add(b: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """(c, b/c) with c the numeric coefficient of one of b's terms (or 1) minimizing nodes(b/c)."""
    best = (nodes(b), sympy.Integer(1), b)
    for t in b.args:
        c = abs(_split_number(t)[0])
        if c not in (0, 1):
            bc = sympy.expand(b / c)
            n = nodes(bc)
            if n < best[0]:
                best = (n, c, bc)
    return best[1], best[2]


def _split_number(e: sympy.Expr) -> tuple[sympy.Expr, list]:
    coeff, rest = sympy.Integer(1), []
    for f in sympy.Mul.make_args(e):
        if f.is_number:  # numeric, including an irrational constant such as sqrt(2): one node
            coeff *= f
        else:
            rest.append(f)
    return coeff, rest


def _factors(e: sympy.Expr):
    """(numeric coefficient, positive-power factors, negative-power factors) of a product.

    A sum factor is divided by the numeric coefficient of one of its terms when that lowers its
    count (1000*N + 813 -> N + 813/1000), the number moving into the product's coefficient."""
    coeff, rest = _split_number(e)
    num, den = [], []
    for f in rest:
        b, x = f.as_base_exp()
        if not (x.is_Integer and x != 0):
            raise ValueError(f"non-integer power {f}")
        k = int(x)
        if b.is_Add:
            c, b = _normalize_add(b)
            coeff *= c ** k
        (den if k < 0 else num).append((b, abs(k)))
    return coeff, num, den


def _prod_cost(items) -> int:
    costs = []
    for b, k in items:
        if POW_OPERATOR[0] and k > 1:
            costs.append(nodes(b) + 2)  # base ^ exponent, as data/models.json counts it
        else:
            costs += [nodes(b)] * k
    return sum(costs) + len(costs) - 1 if costs else 0


def _term_cost(e: sympy.Expr) -> tuple[int, bool]:
    """Cost of a term with its sign dropped, and whether its sign is negative."""
    coeff, num, den = _factors(e)
    neg = bool(coeff < 0)
    c = abs(coeff)
    n_items = len(num) + (1 if c != 1 else 0)
    cost = _prod_cost(num) + (1 if c != 1 else 0) + (1 if num and c != 1 else 0)
    if den:
        if n_items == 0:
            cost = 1  # constant 1 as numerator
        cost += _prod_cost(den) + 1
    elif n_items == 0:
        cost = 1
    return cost, neg


def nodes(e: sympy.Expr) -> int:
    if e.is_Symbol or e.is_number:
        return 1
    if e.is_Add:
        parts = [_term_cost(t) for t in e.args]
        total = sum(c for c, _ in parts) + len(parts) - 1
        if all(n for _, n in parts):
            # every term negative: a leading negation costs a constant and an operator unless a
            # term carries a numeric coefficient that absorbs the sign
            if not any(t.as_coeff_Mul()[0] != -1 for t in e.args):
                total += 2
        return total
    cost, neg = _term_cost(e)
    if neg and e.as_coeff_Mul()[0] == -1:
        cost += 2
    return cost


def monic_nodes(rhs: str, species: list[str]) -> int:
    form = canonical_form(rhs, species)
    num = sympy.Add(*[t.coefficient * t.remainder for t in form.numerator])
    den = sympy.Add(*[t.coefficient * t.remainder for t in form.denominator])
    if den == 1:
        return nodes(num)
    return nodes(num) + nodes(den) + 1


def kinetic_class(rhs: sympy.Expr, dyn_syms: set) -> tuple[str, list[str]]:
    _, den = sympy.fraction(sympy.cancel(sympy.together(rhs)))
    ds = sorted(str(s) for s in den.free_symbols & dyn_syms)
    return ("saturating" if ds else "mass_action"), ds


# ---------------------------------------------------------------------------------------------

def manifest_hash() -> str:
    proc = subprocess.run([sys.executable, "-B", str(ROOT / "data/verify_manifest.py")],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"data/verify_manifest.py exited {proc.returncode}: {proc.stdout}{proc.stderr}")
    return re.search(r"manifest_hash ([0-9a-f]{64})", proc.stdout).group(1)


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def calibration(models: list[dict]) -> dict:
    """node counts of this module against data/models.json node_count, all equations: c13 counting
    and data/models.json-style counting (power operator), and the kinetic-class rule."""
    rows, mism, mism_pow, cls = 0, [], [], []
    for m in models:
        syms = {sympy.Symbol(s) for s in m["dynamic_species"]}
        for eq in m["equations"]:
            e = parse(eq["deposited_rhs"], m["dynamic_species"])
            n = nodes(e)
            POW_OPERATOR[0] = True
            n_pow = nodes(e)
            POW_OPERATOR[0] = False
            k, _ = kinetic_class(e, syms)
            rows += 1
            key = {"model_id": m["model_id"], "variable": eq["variable"],
                   "node_count_models_json": eq["node_count"]}
            if n != eq["node_count"]:
                mism.append({**key, "node_count_c13": n})
            if n_pow != eq["node_count"]:
                mism_pow.append({**key, "node_count_pow_operator": n_pow})
            if k != eq["kinetic_class"]:
                cls.append({**key, "class_models_json": eq["kinetic_class"], "class_here": k})
    return {"equations": rows, "c13_count_mismatches": mism, "pow_operator_count_mismatches": mism_pow,
            "kinetic_class_mismatches": cls}


def derivation_check(models: list[dict]) -> dict:
    """derive() on the 20 data/models.json SBML files against their deposited_rhs: dynamic species,
    exact difference after cancel, else max relative difference at fixed points; node counts of
    expand(derived) against those of deposited_rhs."""
    rows = []
    for m in models:
        sp = m["dynamic_species"]
        try:
            d = derive(ROOT / "data" / m["sbml_path"])
        except Reject as exc:
            rows.append({"model_id": m["model_id"], "error": str(exc)})
            continue
        row = {"model_id": m["model_id"], "species_match": sorted(d["dynamic"]) == sorted(sp), "equations": []}
        if row["species_match"]:
            pts = [{sympy.Symbol(s): sympy.Rational(7 + 3 * ((i + j) % 5), 10) for i, s in enumerate(sp)}
                   for j in range(3)]
            for eq in m["equations"]:
                a = parse(str(d["rhs"][eq["variable"]]), sp)
                b = parse(eq["deposited_rhs"], sp)
                exact = sympy.cancel(sympy.together(a - b)) == 0
                rel = 0.0 if exact else max(abs(float((a - b).xreplace(pt))) / max(abs(float(b.xreplace(pt))), 1e-300)
                                            for pt in pts)
                row["equations"].append({"variable": eq["variable"], "exact_equal": exact, "max_rel_diff": rel,
                                         "node_count_expand_derived": nodes(sympy.expand(a)),
                                         "node_count_deposited": nodes(b),
                                         "node_count_as_derived": nodes(a),
                                         "node_count_monic": monic_nodes(str(a), sp)})
        rows.append(row)
    eqs = [e for r in rows for e in r.get("equations", [])]
    return {"models": rows, "n_models_species_match": sum(r.get("species_match", False) for r in rows),
            "n_equations": len(eqs), "max_rel_diff": max(e["max_rel_diff"] for e in eqs),
            "n_node_count_equal": sum(e["node_count_expand_derived"] == e["node_count_deposited"] for e in eqs)}


def main() -> None:
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mhash = manifest_hash()
    data_models = json.loads((ROOT / "data/models.json").read_text())["models"]
    excluded = {m["model_id"]: m["stratum"] for m in data_models}
    cal = calibration(data_models)
    dcheck = derivation_check(data_models)

    dyn_rows = read_csv(SET01 / "candidates_dynamic.csv")
    short = {r["model_id"]: r for r in read_csv(SET01 / "shortlist.csv")}
    pscores = read_csv(SET01 / "pilot_scores.csv")
    pilots = {r["model_id"]: r for r in read_csv(SET01 / "pilots.csv")}
    passed = [r for r in dyn_rows if r["verdict"] == "pass"]
    pool = [r for r in passed if r["model_id"] not in excluded]

    out_models = []
    for r in pool:
        mid = r["model_id"]
        xml = SET01 / "_cache" / f"{mid}.xml"
        metaf = SET01 / "_cache" / f"{mid}.meta.json"
        name = short.get(mid, {}).get("name") or (json.loads(metaf.read_text()).get("name") if metaf.exists() else None)
        rec = {"model_id": mid, "name": name,
               "sbml_cache": str(xml), "sbml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
               "set01_n_species": int(r["n_species"]) if r["n_species"] else None,
               "horizon": float(r["horizon"]) if r["horizon"] else None,
               "horizon_basis": r["horizon_basis"]}
        per_eq = {}
        for p in pscores:
            if p["model_id"] == mid:
                per_eq[p["target"]] = {"sigma_form_recovered": p["sigma_form_recovered"] == "True",
                                       "package_form_recovered": p["package_form_recovered"] == "True",
                                       "outcome": p["outcome"]}
        if per_eq:
            rec["pilot"] = {"source": "pilot_scores.csv", "per_equation": per_eq}
        elif mid in pilots:
            rec["pilot"] = {"source": "pilots.csv", "n_equations": int(pilots[mid]["n_equations"]),
                            "n_form_recovered": int(pilots[mid]["n_form_recovered"])}
        else:
            rec["pilot"] = None
        try:
            d = derive(xml)
            dyn = d["dynamic"]
            if not 2 <= len(dyn) <= 7:
                raise Reject(f"{len(dyn)} dynamic variables (2-7 required)")
            syms = {sympy.Symbol(s) for s in dyn}
            eqs = []
            for v in dyn:
                raw = parse(str(d["rhs"][v]), dyn)
                e = sympy.expand(raw)
                k, ds = kinetic_class(e, syms)
                entry = {"variable": v, "kinetic_class": k, "denominator_species": ds,
                         "node_count": nodes(e), "node_count_as_derived": nodes(raw),
                         "deposited_rhs_derived": str(e), "rhs_as_derived": str(raw)}
                try:
                    entry["node_count_monic"] = monic_nodes(str(e), dyn)
                except Exception as exc:  # noqa: BLE001
                    entry["node_count_monic"] = None
                    entry["node_count_monic_error"] = str(exc)
                pe = per_eq.get(v)
                entry["pilot_form_recovered"] = pe["sigma_form_recovered"] if pe else None
                entry["node_count_min"] = min(x for x in (entry["node_count"], entry["node_count_as_derived"],
                                                          entry["node_count_monic"]) if x is not None)
                eqs.append(entry)
            rec.update({
                "structural_pass": True, "species": dyn, "n_species": len(dyn),
                "rate_rule_parameters": d["rate_rule_parameters"],
                "zero_rhs_species_removed": d["zero_rhs_removed"],
                "initial_values": d["initial"],
                "zero_ic": any(x == 0 for x in d["initial"].values()),
                "zero_ic_species": [k for k, x in d["initial"].items() if x == 0],
                "equations": eqs,
                "n_saturating": sum(e["kinetic_class"] == "saturating" for e in eqs),
                "max_node_count": max(e["node_count"] for e in eqs),
                "max_node_count_monic": max((e["node_count_monic"] for e in eqs
                                             if e["node_count_monic"] is not None), default=None),
            })
            if per_eq:
                rec["pilot_saturating_recovered"] = sum(
                    1 for e in eqs if e["kinetic_class"] == "saturating" and e["pilot_form_recovered"])
            else:
                rec["pilot_saturating_recovered"] = None
            rec["max_node_count_min"] = max(e["node_count_min"] for e in eqs)
            rec["qualifies_on_node_count_min"] = bool(rec["n_saturating"] and rec["max_node_count_min"] <= MAXSIZE)
            over = [e["variable"] for e in eqs if e["node_count"] > MAXSIZE]
            if over:
                rec["qualifies"], rec["reason"] = False, f"node_count > {MAXSIZE} for {over}"
            elif rec["n_saturating"] == 0:
                rec["qualifies"], rec["reason"] = False, "no saturating equation"
            else:
                rec["qualifies"], rec["reason"] = True, None
        except Reject as exc:
            rec.update({"structural_pass": False, "qualifies": False, "reason": str(exc)})
        except Exception as exc:  # noqa: BLE001
            rec.update({"structural_pass": False, "qualifies": False,
                        "reason": f"derivation error: {type(exc).__name__}: {exc}"})
        out_models.append(rec)

    def rank_key(m):
        return (-m["n_saturating"], -(m["pilot_saturating_recovered"] or 0), m["max_node_count"])

    qual = sorted([m for m in out_models if m["qualifies"]], key=rank_key)
    for i, m in enumerate(qual, 1):
        m["rank"] = i
    pairs = []
    for a, b in itertools.combinations(qual, 2):
        s = a["n_saturating"] + b["n_saturating"]
        if s >= 5:
            pairs.append({"models": [a["model_id"], b["model_id"]], "saturating_sum": s,
                          "equations_sum": len(a["equations"]) + len(b["equations"]),
                          "max_node_count": max(a["max_node_count"], b["max_node_count"]),
                          "zero_ic_any": a["zero_ic"] or b["zero_ic"],
                          "rank_sum": a["rank"] + b["rank"]})
    pairs.sort(key=lambda p: (-p["saturating_sum"], p["zero_ic_any"], p["max_node_count"], p["rank_sum"]))

    reasons: dict[str, int] = {}
    for m in out_models:
        if not m["qualifies"]:
            key = re.sub(r"\[.*\]|\(.*\)|\d+ dynamic", lambda x: "" if x.group(0)[0] in "[(" else "N dynamic",
                         m["reason"]).strip()
            reasons[key] = reasons.get(key, 0) + 1
    result = {
        "script": "srcontrol/perturb_c_biomodels_list.py", "script_sha256": script_sha,
        "manifest_hash": mhash, "set01_selection_dir": str(SET01),
        "pool_rule": "candidates_dynamic.csv verdict pass, minus data/models.json stratum A and B",
        "n_dynamic_pass": len(passed), "n_excluded_stratum_ab": len(passed) - len(pool),
        "n_pool": len(pool), "n_structural_pass": sum(m["structural_pass"] for m in out_models),
        "n_qualifying": len(qual), "exclusion_reasons": reasons,
        "qualification_rule": f"structural filters pass, every equation node_count <= {MAXSIZE}, >= 1 saturating",
        "rank_rule": "n_saturating desc, pilot saturating recovered desc (missing = 0), max_node_count asc",
        "pair_rule": "qualifying pairs with saturating sum >= 5; sorted by saturating sum desc, no zero IC first, max node count asc, rank sum asc",
        "node_count_calibration": cal,
        "derivation_check_data_models": dcheck,
        "n_qualifying_on_node_count_min": sum(bool(m.get("qualifies_on_node_count_min")) for m in out_models),
        "models": out_models, "ranking": [m["model_id"] for m in qual], "pairs": pairs,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = ["# BioModels replacement candidates", "",
             f"Pool {len(pool)} (set_01 dynamic pass {len(passed)} minus {len(passed) - len(pool)} stratum A/B); "
             f"structural pass {result['n_structural_pass']}; qualifying {len(qual)}. "
             f"manifest_hash {mhash}; script sha256 {script_sha}.", "",
             "max node = max over equations of node_count (PySR c13 counting on sympy.expand of the SBML-derived RHS, the "
             "form of data/models.json deposited_rhs; on deposited_rhs this counting reproduces data/models.json node_count "
             f"on {cal['equations'] - len(cal['c13_count_mismatches'])} of {cal['equations']} equations, "
             f"with x**k as one power operator {cal['equations'] - len(cal['pow_operator_count_mismatches'])} of {cal['equations']}; "
             "865 B = 35, 1023 Immune_cells = 37). max node (min form) = max over equations of the least count over the "
             "expanded form, the SBML-derived form and the monic canonical form. Qualification uses max node. Pilot = set_01 pilot saturating equations recovered (pilot_scores.csv) or model-level "
             "n_form_recovered/n_equations (pilots.csv); '-' = no pilot.", "",
             "## Top 12 qualifying models", "",
             "| rank | model | name | species | eqs | saturating | max node | max node (min form) | zero IC | horizon | basis | pilot |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in qual[:12]:
        p = m["pilot"]
        ptxt = "-" if p is None else (f"{m['pilot_saturating_recovered']} sat" if p["source"] == "pilot_scores.csv"
                                      else f"{p['n_form_recovered']}/{p['n_equations']}")
        lines.append(f"| {m['rank']} | {m['model_id']} | {m['name']} | {m['n_species']} | {len(m['equations'])} | "
                     f"{m['n_saturating']} | {m['max_node_count']} | {m['max_node_count_min']} | "
                     f"{'yes' if m['zero_ic'] else 'no'} | {m['horizon']} | {m['horizon_basis']} | {ptxt} |")
    lines += ["", "## Top pairs (saturating sum >= 5)", "",
              "| models | saturating sum | equations | max node | zero IC in pair |", "|---|---|---|---|---|"]
    for p in pairs[:15]:
        lines.append(f"| {' + '.join(p['models'])} | {p['saturating_sum']} | {p['equations_sum']} | "
                     f"{p['max_node_count']} | {'yes' if p['zero_ic_any'] else 'no'} |")
    extra = [m for m in out_models if m.get("qualifies_on_node_count_min") and not m["qualifies"]]
    lines += ["", f"Pairs listed: {min(len(pairs), 15)} of {len(pairs)}.", "",
              "## Models that qualify only on node_count_min (a shorter algebraically equal form)", "",
              "| model | name | species | saturating | max node | max node (min form) | horizon |", "|---|---|---|---|---|---|---|"]
    for m in extra:
        lines.append(f"| {m['model_id']} | {m['name']} | {m['n_species']} | {m['n_saturating']} | "
                     f"{m['max_node_count']} | {m['max_node_count_min']} | {m['horizon']} |")
    lines += ["", f"Derivation check on the 20 data/models.json SBML files: species match {dcheck['n_models_species_match']} "
              f"of 20; {dcheck['n_equations']} equations, max relative difference to deposited_rhs "
              f"{dcheck['max_rel_diff']:.2e}; node_count of expand(derived) equal to that of deposited_rhs on "
              f"{dcheck['n_node_count_equal']} of {dcheck['n_equations']}.", "",
              "## Exclusion reasons (non-qualifying pool models)", ""]
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {v}: {k}")
    (OUT / "candidates.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: result[k] for k in ("n_pool", "n_structural_pass", "n_qualifying", "exclusion_reasons")}))
    print("calibration:", cal["equations"], "equations; c13 mismatches", len(cal["c13_count_mismatches"]),
          "pow mismatches", len(cal["pow_operator_count_mismatches"]), "class mismatches",
          len(cal["kinetic_class_mismatches"]))


if __name__ == "__main__":
    main()
