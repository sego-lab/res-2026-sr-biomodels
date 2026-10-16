"""Part 2, step 1 (alternative models): the distinct term structures on the discovery fronts, their
classes, and their adequacy as discovered.

    <python> hypotheses/clot/scripts/structures.py

Reads hypotheses/clot/data/pysr_discovery.json (run_pysr.py discovery) and published_model.json.
Each front member's sympy expression is expanded into a polynomial in y, v, u; with the operators
+ - * only, the expansion is exact. A monomial whose largest contribution on the run's data rows is
below 1e-9 of the largest value of the whole expression on those rows is floating-point residue of
the expansion and is dropped (the count is reported). The term structure of a member is its set of
monomials; structures are deduplicated across runs and numbered S0001, S0002, ... by number of
terms, then name.

Every member is integrated (y' = v, v' = f, from y = 0.25, v = 0 at t0) over its own donor's CAT
curve with its discovered coefficients and scored by R-squared against the donor's TEG record. It
is adequate when that R-squared is at least the published model's (common convention) on the same
donor minus 0.05.

Writes hypotheses/clot/data/structures.json.
"""

from __future__ import annotations

import numpy as np
import sympy

import clot_common as C

SYMS = sympy.symbols(C.VARS)
RESIDUE = 1e-9


def expand(expr: str, rows: np.ndarray) -> tuple[list[tuple[int, int, int]], list[float], int]:
    """Monomials and coefficients of a front member, with residue terms removed."""
    poly = sympy.Poly(sympy.expand(sympy.sympify(expr, locals=dict(zip(C.VARS, SYMS)))), *SYMS)
    terms = [(tuple(int(e) for e in m), float(c)) for m, c in poly.terms() if float(c) != 0.0]
    if not terms:
        return [], [], 0
    monos, coef = zip(*terms)
    signed = np.prod(rows[:, None, :] ** np.array(monos, float)[None], axis=2) * np.array(coef)
    total = float(np.max(np.abs(signed.sum(axis=1))))
    keep = [k for k in range(len(monos)) if np.max(np.abs(signed[:, k])) >= RESIDUE * max(total, 1e-300)]
    order = sorted(keep, key=lambda k: C.monomial_order(monos[k]))
    return [monos[k] for k in order], [coef[k] for k in order], len(monos) - len(keep)


def main() -> int:
    d = C.load_data()
    t = d["t"]
    pub = C.read_json(C.DATA / "published_model.json")
    bar = [p["r2_published"]["common"] - C.MARGIN for p in pub["donors"]]
    disc = C.read_json(C.DATA / "pysr_discovery.json")

    structures: dict[tuple, dict] = {}
    n_members = n_dropped = 0
    for run in disc["runs"]:
        i = run["donor"] - 1
        v, _ = C.rate_and_acceleration(t, d["y"][i])
        rows = np.column_stack([d["y"][i], v, d["u"][i]])
        inp = C.Input(t, d["u"][i])
        for m in run["front"]:
            n_members += 1
            monos, coef, dropped = expand(m["sympy"], rows)
            n_dropped += dropped
            if not monos:
                continue
            key = C.sort_monomials(monos)
            assert list(key) == monos, (key, monos)
            r2 = C.r_squared(d["y"][i], C.PolyField(key, inp).simulate(coef, t))
            s = structures.setdefault(key, {"monomials": [list(x) for x in key], "occurrences": []})
            s["occurrences"].append({
                "run": run["id"], "donor": run["donor"], "seed": run["seed"], "complexity": m["complexity"],
                "loss": m["loss"], "equation": m["equation"], "coefficients": coef,
                "r2": r2, "adequate": bool(r2 >= bar[i]), "residue_terms_dropped": dropped})

    out = []
    for key in sorted(structures, key=lambda k: (len(k), C.structure_name(k))):
        s = structures[key]
        occ = s["occurrences"]
        best = max(occ, key=lambda o: o["r2"])
        out.append({
            "id": f"S{len(out) + 1:04d}", "name": C.structure_name(key), "monomials": s["monomials"],
            "n_terms": len(key), "class": C.class_of(key), "inert": C.is_inert(key),
            "thrombin": C.carries_thrombin(key),
            "n_occurrences": len(occ), "donors_found": sorted({o["donor"] for o in occ}),
            "donors_adequate_as_discovered": sorted({o["donor"] for o in occ if o["adequate"]}),
            "best_discovered": {"run": best["run"], "donor": best["donor"], "r2": best["r2"],
                                "coefficients": best["coefficients"]},
            "occurrences": occ,
        })
    adequate = [s for s in out if s["donors_adequate_as_discovered"]]
    print(f"{len(disc['runs'])} runs, {n_members} front members, {n_dropped} residue terms dropped, "
          f"{len(out)} distinct structures ({sum(s['inert'] for s in out)} inert, "
          f"{sum(s['thrombin'] for s in out)} carrying u), {len(adequate)} adequate on their own donor as "
          f"discovered, in {len({s['class'] for s in adequate})} classes")
    C.write_json(C.DATA / "structures.json", {
        "source": "pysr_discovery.json", "n_runs": len(disc["runs"]), "n_front_members": n_members,
        "residue_threshold": RESIDUE, "n_residue_terms_dropped": n_dropped,
        "adequacy": f"R-squared >= published R-squared (common convention) - {C.MARGIN}",
        "bar": bar, "families": list(C.FAMILIES), "structures": out,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
