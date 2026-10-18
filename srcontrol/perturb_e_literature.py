"""perturb-e: literature evaluation of the equations lost at the adopted control
fd8-m201: alternative extraction and verdict assembly.

    .venv/bin/python -m srcontrol.perturb_e_literature extract
    .venv/bin/python -m srcontrol.perturb_e_literature assemble

Both commands record data provenance (srcontrol.perturb_d_v5lex.data_provenance) and the sha256 of
this module and of every srcontrol module it imports (script_sha256) in their output.
extract    reads runs/perturb-e/control/v5lex/m201/pairs.jsonl rows with config_id fd8-m201 and
           verdict false (14 pairs, 5 equations). Per equation: deposited skeleton, deposited_rhs and
           kinetic class (data/models.json; runs/perturb-c/models/candidates_gate.json for
           BIOMD0000000900), k*, the unrecovered pairs with class, every distinct selected skeleton
           (an alternative, id <model>__<variable>__a<k>, k = 1.. in order of first pool) with pools,
           free-coefficient count, node count, L / L_star per pool, and a term-by-term difference
           from the deposited skeleton (monomials of numerator and denominator in the deposited
           only, the alternative only, both; sympy on the skeleton strings, coefficients p_i
           ignored); and the isDescribedBy identifiers of the model's SBML file (data/models/<id>.xml;
           runs/perturb-c/models/BIOMD0000000900.xml). Writes
           runs/perturb-e/literature/alternatives.json.
assemble   reads runs/perturb-e/literature/eq/<model>__<variable>.json, one per equation in
           alternatives.json, validates, and writes runs/perturb-e/literature/evaluation.json. Exits
           non-zero and writes nothing on any validation failure.

Equation file schema (eq/<model>__<variable>.json):
  {
   "model_id": str, "variable": str            # equal to the file name
   "primary_publication": {
       "id": str (PMID or DOI), "title": str,
       "stated_basis_for_deposited_law": str,  # what the publication states as basis of the law
       "quoted_passage": str},
   "searches": [ {"date": str, "tool": str, "query": str, "hit_count": int, "error": str|null} ],
                                               # at least one entry
   "alternatives": [ {                         # exactly one per alternative id of alternatives.json
       "id": str,
       "verdict": "supported" | "contradicted" | "not supported" | "insufficient",
       "term_difference": object,              # equal to the alternatives.json entry's
       "sources": [ {"id": str (PMID or DOI), "title": str, "quoted_passage": str,
                     "reading": str} ],        # non-empty unless verdict is "insufficient"
       "reasoning": str } ]
  }
Unknown alternative ids, a duplicate id, a missing id, a missing or wrongly typed field, or an
eq file for an equation not in alternatives.json fail validation. VERDICT_RULE is the verdict
rule.

No fit is run; neither pysr nor roadrunner is imported.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import sympy

import srcontrol.perturb_d_v5lex as v5
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

THIS_FILE = "srcontrol/perturb_e_literature.py"
SCRIPT_FILES = {
    THIS_FILE: "literature module (this file)",
    "srcontrol/__init__.py": "package",
    "srcontrol/perturb_d_v5lex.py": "data_provenance, now_utc, write_json, rel (imported unchanged)",
    "srcontrol/gap_report.py": "imported by perturb_d_v5lex; not run",
    "srcontrol/identifiability.py": "imported by gap_report",
    "srcontrol/perturb_c_models_pin.py": "verify (data provenance, via perturb_d_v5lex.data_provenance)",
    "srcontrol/pool.py": "imported by perturb_d_v5lex",
    "srcontrol/pooled_score.py": "verify_manifest (data provenance, via perturb_d_v5lex.data_provenance)",
    "srcontrol/recovery.py": "REPO_ROOT",
    "srcontrol/score.py": "imported by perturb_d_v5lex",
}
LIT = REPO_ROOT / "runs" / "perturb-e" / "literature"
ALT_JSON = LIT / "alternatives.json"
EQ_DIR = LIT / "eq"
EVAL_JSON = LIT / "evaluation.json"
CONTROL_PAIRS = REPO_ROOT / "runs" / "perturb-e" / "control" / "v5lex" / "m201" / "pairs.jsonl"
CONTROL_ID = "fd8-m201"
MODELS_JSON = REPO_ROOT / "data" / "models.json"
GATE_JSON = REPO_ROOT / "runs" / "perturb-c" / "models" / "candidates_gate.json"
EXPECTED_ALTERNATIVES = 11
EXPECTED_EQUATIONS = 5
VERDICTS = ("supported", "contradicted", "not supported", "insufficient")

VERDICT_RULE = (
    "supported, when a retrieved peer-reviewed source reports measurements of the modelled process "
    "(in the modelled system or one the source states is comparable) that the alternative's "
    "functional form describes and the source attributes to that form, or fits that form to such "
    "measurements; contradicted, when a retrieved source reports measurements the alternative's "
    "form cannot describe (a measured dependence the form lacks, or carries with the opposite sign "
    "or curvature); not supported, when retrieved sources report data on the process but give no "
    "evidence for the form; insufficient, when the recorded search finds no source with data on "
    "the process."
)


# ---------------------------------------------------------------------------------------------
# Script sha256, data provenance
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_sha256() -> dict:
    return {f: sha256_file(REPO_ROOT / f) for f in SCRIPT_FILES}


def imported_srcontrol_files() -> set[str]:
    out = set()
    for name, mod in list(sys.modules.items()):
        if name == "srcontrol" or name.startswith("srcontrol."):
            f = getattr(mod, "__file__", None)
            if f:
                out.add(str(Path(f).resolve().relative_to(REPO_ROOT)))
    if __name__ == "__main__":
        out.add(THIS_FILE)
    return out


def data_provenance_block(rec1: dict) -> dict:
    return {k: rec1[k] for k in ("manifest_hash", "verify_manifest_exit_code",
                                 "models_manifest_hash", "models_manifest_verify_exit_code")}


# ---------------------------------------------------------------------------------------------
# Skeleton term difference
# ---------------------------------------------------------------------------------------------


def _monomials(expr) -> list[str]:
    """Distinct monomials of an expanded polynomial with every p_i set to 1 (coefficients ignored)."""
    expr = sympy.expand(expr)
    out = set()
    for term in sympy.Add.make_args(expr):
        mono = term.subs({s: 1 for s in term.free_symbols if re.fullmatch(r"p\d+", s.name)})
        coeff, rest = mono.as_coeff_Mul()
        out.add(str(rest))
    return sorted(out)


def parse_skeleton(s: str) -> dict:
    names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", s))
    local = {n: sympy.Symbol(n) for n in names}
    expr = sympy.sympify(s, locals=local)
    num, den = sympy.fraction(sympy.together(expr)) if den_is_present(expr) else (expr, sympy.Integer(1))
    return {"numerator": _monomials(num), "denominator": _monomials(den)}


def den_is_present(expr) -> bool:
    return any(a.is_Pow and a.exp.is_negative for t in sympy.Add.make_args(expr)
               for a in sympy.Mul.make_args(t))


def term_difference(dep: str, alt: str) -> dict:
    d, a = parse_skeleton(dep), parse_skeleton(alt)
    out = {}
    for part in ("numerator", "denominator"):
        ds, as_ = set(d[part]), set(a[part])
        out[part] = {"deposited_only": sorted(ds - as_), "alternative_only": sorted(as_ - ds),
                     "both": sorted(ds & as_)}
    out["note"] = ("monomials after expansion with every p_i set to 1; denominator '1' is a "
                   "skeleton without a quotient")
    return out


# ---------------------------------------------------------------------------------------------
# SBML identifiers
# ---------------------------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _identifier(resource: str) -> dict:
    m = re.search(r"(?:identifiers\.org/|urn:miriam:)(.+)$", resource)
    tail = m.group(1) if m else resource
    kind, _, ident = tail.replace(":", "/", 1).partition("/") if "identifiers.org" in resource \
        else tail.partition(":")
    return {"resource": resource, "kind": kind, "id": ident}


def sbml_publications(path: Path) -> dict:
    root = ET.parse(path).getroot()
    parent = {c: p for p in root.iter() for c in p}
    found = {}
    for el in root.iter():
        rel_name = _local(el.tag)
        if rel_name not in ("isDescribedBy", "isDerivedFrom"):
            continue
        anc = parent.get(el)
        owner = None
        while anc is not None:
            if "sbml" in anc.tag and _local(anc.tag) in (
                    "model", "species", "reaction", "parameter", "compartment", "rateRule"):
                owner = _local(anc.tag)
                break
            anc = parent.get(anc)
        for li in el.iter():
            if _local(li.tag) != "li":
                continue
            res = [v for k, v in li.attrib.items() if k.endswith("resource")]
            if not res:
                continue
            idn = _identifier(res[0])
            key = (rel_name, idn["kind"], idn["id"], owner)
            if key not in found:
                found[key] = {"relation": rel_name, "kind": idn["kind"], "id": idn["id"],
                              "owner_element": owner, "resource": res[0]}
    entries = sorted(found.values(), key=lambda e: (e["relation"], e["kind"], e["id"],
                                                    str(e["owner_element"])))
    primary = []
    for e in entries:
        e["model_level"] = e["owner_element"] == "model"
        e["publication_identifier"] = e["kind"] in ("pubmed", "doi")
        if e["relation"] == "isDescribedBy" and e["model_level"] and e["publication_identifier"]:
            if e["id"] not in [p["id"] for p in primary]:
                primary.append({"kind": e["kind"], "id": e["id"]})
    return {"file": v5.rel(path), "sha256": sha256_file(path), "primary_publication": primary,
            "all_isDescribedBy_isDerivedFrom": entries}


def sbml_path(model_id: str) -> Path:
    p = REPO_ROOT / "data" / "models" / f"{model_id}.xml"
    if p.exists():
        return p
    q = REPO_ROOT / "runs" / "perturb-c" / "models" / f"{model_id}.xml"
    if q.exists():
        return q
    raise SystemExit(f"no SBML file for {model_id}")


# ---------------------------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------------------------


def deposited_info() -> dict:
    out = {}
    for m in json.loads(MODELS_JSON.read_text())["models"]:
        for e in m["equations"]:
            out[(m["model_id"], e["variable"])] = {
                "deposited_rhs": e["deposited_rhs"], "kinetic_class": e["kinetic_class"],
                "denominator_species": e["denominator_species"], "source": v5.rel(MODELS_JSON)}
    gate = json.loads(GATE_JSON.read_text())
    for mid, m in gate["models"].items():
        for e in m["equations"]:
            out.setdefault((mid, e["variable"]), {
                "deposited_rhs": e["deposited_rhs"], "kinetic_class": e["kinetic_class"],
                "denominator_species": e["denominator_species"], "source": v5.rel(GATE_JSON)})
    return out


def extract() -> int:
    rec1 = v5.data_provenance()
    rows = [r for r in map(json.loads, open(CONTROL_PAIRS)) if r["config_id"] == CONTROL_ID]
    lost = [r for r in rows if not r["verdict"]]
    dep = deposited_info()
    eqs: dict = {}
    for r in lost:
        key = (r["model_id"], r["variable"])
        eq = eqs.setdefault(key, {"model_id": key[0], "variable": key[1],
                                  "deposited_skeleton": r["deposited_skeleton"],
                                  "k_star": r["k_star"], "unrecovered_pairs": [], "alternatives": []})
        if eq["deposited_skeleton"] != r["deposited_skeleton"] or eq["k_star"] != r["k_star"]:
            raise SystemExit(f"deposited skeleton or k* differs between pairs of {key}")
        if r["kinetic_class"] != dep[key]["kinetic_class"]:
            raise SystemExit(f"kinetic class differs from deposited record for {key}")
        eq["unrecovered_pairs"].append({"pool": r["pool"], "class": r["class"],
                                        "L_star": r["L_star"], "selected_skeleton":
                                        r["selected_skeleton"]})
        sel = r["selected"]
        alts = eq["alternatives"]
        a = next((x for x in alts if x["skeleton"] == r["selected_skeleton"]), None)
        if a is None:
            a = {"id": f"{key[0]}__{key[1]}__a{len(alts) + 1}", "skeleton": r["selected_skeleton"],
                 "pools": [], "free_coefficients": sel["n_params"], "node_count": sel["node_count"],
                 "per_pool": [],
                 "term_difference": term_difference(r["deposited_skeleton"], r["selected_skeleton"])}
            alts.append(a)
        elif (a["free_coefficients"], a["node_count"]) != (sel["n_params"], sel["node_count"]):
            raise SystemExit(f"coefficient or node count differs for {a['id']}")
        a["pools"].append(r["pool"])
        a["per_pool"].append({"pool": r["pool"], "class": r["class"], "L": sel["L"],
                              "L_star": r["L_star"], "L_over_L_star": sel["L"] / r["L_star"],
                              "branch": sel.get("branch"), "d_witness": r["d_witness"]})
    equations = []
    for key in sorted(eqs):
        eq = eqs[key]
        eq.update({k: dep[key][k] for k in ("deposited_rhs", "kinetic_class", "denominator_species")})
        eq["deposited_source"] = dep[key]["source"]
        eq["publications"] = sbml_publications(sbml_path(key[0]))
        equations.append(eq)
    n_alt = sum(len(e["alternatives"]) for e in equations)
    if len(lost) != 14 or len(equations) != EXPECTED_EQUATIONS or n_alt != EXPECTED_ALTERNATIVES:
        raise SystemExit(f"expected 14 pairs, 5 equations, 11 alternatives; got {len(lost)}, "
                         f"{len(equations)}, {n_alt}")
    doc = {"written_at_utc": v5.now_utc(),
           "command": ".venv/bin/python -m srcontrol.perturb_e_literature extract",
           "data_provenance": data_provenance_block(rec1),
           "script_sha256": current_sha256(),
           "input": f"{v5.rel(CONTROL_PAIRS)} config_id {CONTROL_ID}, verdict false",
           "n_unrecovered_pairs": len(lost), "n_equations": len(equations),
           "n_alternatives": n_alt, "equations": equations}
    v5.write_json(ALT_JSON, doc)
    print(f"wrote {v5.rel(ALT_JSON)}", flush=True)
    for e in equations:
        for a in e["alternatives"]:
            print(a["id"], flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# assemble
# ---------------------------------------------------------------------------------------------


def _is_str(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def validate_eq(path: Path, eq: dict, known: dict) -> list[str]:
    """known: alternative id -> alternatives.json entry, for this equation only."""
    errs = []
    p = path.name

    def need(cond: bool, msg: str) -> None:
        if not cond:
            errs.append(f"{p}: {msg}")

    need(isinstance(eq, dict), "not an object")
    if not isinstance(eq, dict):
        return errs
    need(f"{eq.get('model_id')}__{eq.get('variable')}.json" == p, "model_id/variable differ from file name")
    pub = eq.get("primary_publication")
    need(isinstance(pub, dict), "primary_publication missing")
    if isinstance(pub, dict):
        for k in ("id", "title", "stated_basis_for_deposited_law", "quoted_passage"):
            need(_is_str(pub.get(k)), f"primary_publication.{k} missing or empty")
    ss = eq.get("searches")
    need(isinstance(ss, list) and len(ss) >= 1, "searches missing or empty")
    for i, s in enumerate(ss if isinstance(ss, list) else []):
        need(isinstance(s, dict), f"searches[{i}] not an object")
        if not isinstance(s, dict):
            continue
        for k in ("date", "tool", "query"):
            need(_is_str(s.get(k)), f"searches[{i}].{k} missing or empty")
        need(isinstance(s.get("hit_count"), int) and not isinstance(s.get("hit_count"), bool)
             and s["hit_count"] >= 0, f"searches[{i}].hit_count not a non-negative integer")
        need("error" in s and (s["error"] is None or isinstance(s["error"], str)),
             f"searches[{i}].error missing (null or string)")
    alts = eq.get("alternatives")
    need(isinstance(alts, list), "alternatives missing")
    seen = []
    for i, a in enumerate(alts if isinstance(alts, list) else []):
        need(isinstance(a, dict), f"alternatives[{i}] not an object")
        if not isinstance(a, dict):
            continue
        aid = a.get("id")
        seen.append(aid)
        need(aid in known, f"unknown alternative id {aid!r}")
        need(a.get("verdict") in VERDICTS, f"{aid}: verdict {a.get('verdict')!r} not in {VERDICTS}")
        if aid in known:
            need(a.get("term_difference") == known[aid]["term_difference"],
                 f"{aid}: term_difference differs from alternatives.json")
        need(_is_str(a.get("reasoning")), f"{aid}: reasoning missing or empty")
        src = a.get("sources")
        need(isinstance(src, list), f"{aid}: sources missing")
        if isinstance(src, list):
            need(a.get("verdict") == "insufficient" or len(src) >= 1,
                 f"{aid}: verdict {a.get('verdict')!r} requires at least one source")
            for j, s in enumerate(src):
                need(isinstance(s, dict), f"{aid}: sources[{j}] not an object")
                if isinstance(s, dict):
                    for k in ("id", "title", "quoted_passage", "reading"):
                        need(_is_str(s.get(k)), f"{aid}: sources[{j}].{k} missing or empty")
    for aid in known:
        need(seen.count(aid) == 1, f"alternative id {aid} has {seen.count(aid)} verdict entries")
    return errs


def assemble() -> int:
    rec1 = v5.data_provenance()
    alt = json.loads(ALT_JSON.read_text())
    errs, records = [], {}
    wanted = {f"{e['model_id']}__{e['variable']}": e for e in alt["equations"]}
    files = {p.stem: p for p in sorted(EQ_DIR.glob("*.json"))} if EQ_DIR.is_dir() else {}
    for stem in sorted(set(files) - set(wanted)):
        errs.append(f"{files[stem].name}: equation not in alternatives.json")
    for stem, e in wanted.items():
        if stem not in files:
            errs.append(f"{stem}.json: missing")
            continue
        try:
            eq = json.loads(files[stem].read_text())
        except ValueError as exc:
            errs.append(f"{files[stem].name}: invalid JSON: {exc}")
            continue
        known = {a["id"]: a for a in e["alternatives"]}
        errs += validate_eq(files[stem], eq, known)
        records[stem] = (e, eq, files[stem])
    if errs:
        print("validation failed; nothing written:", file=sys.stderr)
        for m in errs:
            print("  " + m, file=sys.stderr)
        return 1
    per_eq, per_class = {}, {}
    for stem, (e, eq, f) in records.items():
        counts = {v: 0 for v in VERDICTS}
        for a in eq["alternatives"]:
            counts[a["verdict"]] += 1
            c = per_class.setdefault(e["kinetic_class"], {v: 0 for v in VERDICTS})
            c[a["verdict"]] += 1
        per_eq[stem] = {"kinetic_class": e["kinetic_class"], "n_alternatives": len(eq["alternatives"]),
                        "verdict_counts": counts}
    doc = {"written_at_utc": v5.now_utc(),
           "command": ".venv/bin/python -m srcontrol.perturb_e_literature assemble",
           "VERDICT_RULE": VERDICT_RULE, "data_provenance": data_provenance_block(rec1),
           "script_sha256": current_sha256(),
           "inputs": {"alternatives": v5.rel(ALT_JSON), "alternatives_sha256": sha256_file(ALT_JSON),
                      "eq_files": {s: {"file": v5.rel(r[2]), "sha256": sha256_file(r[2])}
                                   for s, r in records.items()}},
           "summary": {"n_equations": len(records),
                       "n_alternatives": sum(v["n_alternatives"] for v in per_eq.values()),
                       "by_equation": per_eq, "by_kinetic_class": per_class},
           "equations": {s: {"deposited_skeleton": r[0]["deposited_skeleton"],
                             "deposited_rhs": r[0]["deposited_rhs"],
                             "kinetic_class": r[0]["kinetic_class"], "k_star": r[0]["k_star"],
                             "unrecovered_pairs": r[0]["unrecovered_pairs"],
                             "publications": r[0]["publications"], "record": r[1]}
                         for s, r in records.items()}}
    v5.write_json(EVAL_JSON, doc)
    print(f"wrote {v5.rel(EVAL_JSON)}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("extract", "assemble"):
        raise SystemExit("usage: .venv/bin/python -m srcontrol.perturb_e_literature "
                         "{extract|assemble}")
    return extract() if argv[0] == "extract" else assemble()


if __name__ == "__main__":
    raise SystemExit(main())
