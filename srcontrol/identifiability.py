"""Per-term and per-equation identifiability of the stratum A skeletons from a data sample.

    .venv/bin/python -m srcontrol.identifiability --sample <sample dir> [--out <path>]

Definition and threshold reasoning: docs/identifiability.md. Summary:

For the deposited skeleton N(x)/D(x) (canonical monic form, srcontrol.recovery), every term t has a
coefficient phi_t (the monic lead of D has phi = 1) and a sensitivity column over the n sample rows

    numerator term n_t:    h_t = n_t(x) / D(x)          (= dy/da_t at the deposited coefficients)
    denominator term d_t:  h_t = -y d_t(x) / D(x)       (= dy/db_t)

and sum_t phi_t h_t = N/D - y = 0 on noise-free data. A term k is assessed against a reference
term r (the lead of D; for the lead itself, the other denominator term with the largest
|phi_t| ||h_t||), whose coefficient fixes the scale:

    s_in(k)   sine of the angle between h_k and span{h_t : t != k, r}
    s_sub(k)  min over library alternatives m of the sine of the angle between h_k and
              span{h_t : t != k, r} + {l_m}; the library is every monomial in all dynamic species
              of total degree <= the skeleton's maximum degree, in numerator position
              (l_m = m / D) and, for a rational skeleton, denominator position (l_m = -y m / D),
              excluding monomials the skeleton already has in that position
    c(k)      |phi_k| ||h_k|| / ||y||   (relative RMS contribution of the term)
    u_drop(k) = c(k) s_in(k)   relative RMS residual of the best fit without term k
    u_sub(k)  = c(k) s_sub(k)  relative RMS residual of the best fit with k replaced by one
              library alternative

Term k is identifiable iff s_sub(k) >= TAU_DISTINGUISH and u_sub(k) >= TAU_DETECT
(both sqrt(float64 eps) = 1.49e-8). Since s_sub <= s_in and u_sub <= u_drop, this implies the
within-skeleton criteria. An equation is identifiable iff every assessed term is identifiable
(numerator terms; for a rational skeleton also every denominator term, lead included).

Output: runs/identifiability/<sample name>/identifiability.json (or --out, under runs/). The file
also carries, for comparison, the Brun et al. (2001) collinearity index of the skeleton parameters.
This module reads samples from .npz files and must not import pysr or roadrunner.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import sympy

from srcontrol.recovery import (MODELS_PATH, REPO_ROOT, _manifest_hash, canonical_form, parse,
                                skeleton, symbol_table)

EPS = float(np.finfo(np.float64).eps)
TAU_DISTINGUISH = math.sqrt(EPS)
TAU_DETECT = math.sqrt(EPS)
BRUN_GAMMA_CRIT = 15.0
N_CANDIDATES = 3            # substitutes re-evaluated with an explicit basis per term
RUNS_DIR = REPO_ROOT / "runs"
OUT_ROOT = RUNS_DIR / "identifiability"

THRESHOLD_REASONING = {
    "TAU_DISTINGUISH": (
        "sqrt(float64 eps) = 1.49e-8 on the sine between a column-normalized sensitivity column "
        "and the span of the others (plus one substitute). The MSE loss has curvature matrix "
        "proportional to the normalized Gram matrix, whose eigenvalues are O(1); a sine s gives "
        "an eigenvalue <= s^2, and s^2 < eps is below float64 resolution relative to O(1). "
        "Independent of sample size and of coefficient scale."),
    "TAU_DETECT": (
        "sqrt(float64 eps) = 1.49e-8 on the relative RMS residual (||residual|| / ||y||) left by "
        "the best competing skeleton. The loss is quadratic in the residual, so a relative "
        "residual u changes the loss by u^2 relative to its scale ||y||^2/n; u^2 < eps is below "
        "float64 resolution of that scale, and sqrt(eps) is the accuracy to which a float64 "
        "minimizer locates coefficients (Gill, Murray and Wright 1981). Relative RMS, so "
        "independent of sample size. It lies 5 orders above the data's relative error "
        "(1.3e-13, finding F7)."),
    "BRUN_GAMMA_CRIT": (
        "15, the upper end of the critical collinearity-index range 10-15 given by Brun et al. "
        "(2001); used for the comparison only."),
}


# ---------------------------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------------------------


def _unit(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns scaled to unit 2-norm; zero or non-finite columns become zero. Returns (unit, norms)."""
    norms = np.linalg.norm(columns, axis=0)
    ok = np.isfinite(norms) & (norms > 0)
    unit = np.zeros_like(columns)
    unit[:, ok] = columns[:, ok] / norms[ok]
    return unit, np.where(ok, norms, 0.0)


def orthonormal_basis(columns: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the column span (SVD; numpy.linalg.matrix_rank default tolerance)."""
    n = columns.shape[0]
    if columns.shape[1] == 0:
        return np.zeros((n, 0))
    u, s, _ = np.linalg.svd(columns, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros((n, 0))
    tol = s[0] * max(columns.shape) * EPS
    return u[:, s > tol]


def residual(basis: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v minus its projection onto span(basis), projected twice for accuracy at small residuals."""
    r = v - basis @ (basis.T @ v)
    return r - basis @ (basis.T @ r)


# ---------------------------------------------------------------------------------------------
# Monomials
# ---------------------------------------------------------------------------------------------


def exponents(remainder: sympy.Expr, symbols: Sequence[sympy.Symbol]) -> tuple[int, ...] | None:
    """Exponent tuple of a monomial remainder in `symbols`; None if it is not a monomial."""
    index = {s: i for i, s in enumerate(symbols)}
    exps = [0] * len(symbols)
    if remainder == 1:
        return tuple(exps)
    for base, power in remainder.as_powers_dict().items():
        if base not in index or not (power.is_Integer and power >= 0):
            return None
        exps[index[base]] += int(power)
    return tuple(exps)


def monomial_library(n_vars: int, degree: int) -> list[tuple[int, ...]]:
    """Every exponent tuple in n_vars variables with total degree <= degree."""
    out = []
    for d in range(degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_vars), d):
            exps = [0] * n_vars
            for i in combo:
                exps[i] += 1
            out.append(tuple(exps))
    return out


def monomial_text(exps: Sequence[int], names: Sequence[str]) -> str:
    parts = [n if e == 1 else f"{n}**{e}" for n, e in zip(names, exps) if e]
    return "*".join(parts) or "1"


def monomial_values(X: np.ndarray, exps: Sequence[int]) -> np.ndarray:
    return np.prod(np.power(X, np.asarray(exps, dtype=float)), axis=1)


# ---------------------------------------------------------------------------------------------
# Assessment of one equation
# ---------------------------------------------------------------------------------------------


def _finite(value: float) -> float | str:
    return value if math.isfinite(value) else str(value)


def assess_equation(rhs, species: Sequence[str], X: np.ndarray, y: np.ndarray | None = None,
                    tau_distinguish: float = TAU_DISTINGUISH,
                    tau_detect: float = TAU_DETECT) -> dict:
    """Per-term and per-equation identifiability of skeleton(rhs) over the rows of X.

    rhs      expression (string or sympy) giving the skeleton and its coefficients
    species  all candidate input variables (columns of X, in order)
    X        (n, S) states
    y        (n,) target dx/dt; if None, rhs evaluated on X
    """
    species = [str(s) for s in species]
    table = symbol_table(species)
    symbols = [table[s] for s in species]
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(species):
        raise ValueError(f"X must have shape (n, {len(species)}); got {X.shape}")
    expr = parse(rhs, species)
    unknown = expr.free_symbols - set(symbols)
    if unknown:
        raise ValueError(f"rhs has symbols outside species: {sorted(map(str, unknown))}")
    if y is None:
        f = sympy.lambdify(symbols, expr, modules="numpy")
        y = np.broadcast_to(np.asarray(f(*X.T), dtype=float), (X.shape[0],)).copy()
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"y has {y.shape[0]} rows, X has {X.shape[0]}")
    n = X.shape[0]

    sk = skeleton(rhs, species)
    form = canonical_form(rhs, species)
    rational = not (len(form.denominator) == 1 and form.denominator[0].remainder == 1)

    # Terms in canonical order: numerator, then denominator (index of lead recorded).
    terms = []
    for t in form.numerator:
        terms.append({"position": "numerator", "remainder": t.remainder,
                      "phi": float(t.coefficient), "lead": False})
    lead_index = len(terms)
    for i, t in enumerate(form.denominator):
        terms.append({"position": "denominator", "remainder": t.remainder,
                      "phi": float(t.coefficient), "lead": i == 0})
    for t in terms:
        t["exps"] = exponents(t["remainder"], symbols)
        if t["exps"] is not None:
            t["values"] = monomial_values(X, t["exps"])
        else:
            g = sympy.lambdify(symbols, t["remainder"], modules="numpy")
            t["values"] = np.broadcast_to(np.asarray(g(*X.T), dtype=float), (n,)).copy()

    D = sum(t["phi"] * t["values"] for t in terms if t["position"] == "denominator")
    with np.errstate(all="ignore"):
        w = 1.0 / D
    if not np.all(np.isfinite(w)):
        raise ValueError("deposited denominator is zero or non-finite on the sample")
    H = np.column_stack([t["values"] * w if t["position"] == "numerator" else -y * t["values"] * w
                         for t in terms])
    phi = np.array([t["phi"] for t in terms])
    Hunit, hnorm = _unit(H)
    y_norm = float(np.linalg.norm(y))
    consistency = float(np.linalg.norm(H @ phi) / y_norm) if y_norm > 0 else float("nan")
    contribution = np.abs(phi) * hnorm / y_norm if y_norm > 0 else np.zeros_like(phi)

    # Library of alternatives.
    known = [t["exps"] for t in terms if t["exps"] is not None]
    degree = max(sum(e) for e in known) if known else 1
    library = monomial_library(len(species), degree)
    num_have = {t["exps"] for t in terms if t["position"] == "numerator"}
    den_have = {t["exps"] for t in terms if t["position"] == "denominator"}
    alt_meta, alt_cols = [], []
    for e in library:
        if e not in num_have:
            alt_meta.append(("numerator", e))
            alt_cols.append(monomial_values(X, e) * w)
    if rational:
        for e in library:
            if e not in den_have:
                alt_meta.append(("denominator", e))
                alt_cols.append(-y * monomial_values(X, e) * w)
    L = np.column_stack(alt_cols) if alt_cols else np.zeros((n, 0))
    Lunit, lnorm = _unit(L)
    alt_ok = lnorm > 0
    Lunit, alt_meta = Lunit[:, alt_ok], [m for m, ok in zip(alt_meta, alt_ok) if ok]

    assessed = list(range(len(terms))) if rational else list(range(lead_index))
    den_others = [i for i in range(lead_index + 1, len(terms))]

    def text(i: int) -> str:
        return sympy.sstr(terms[i]["remainder"])

    out_terms, within_ok = [], []
    for k in assessed:
        if k != lead_index:
            ref = lead_index
        else:
            pool = den_others or [i for i in range(lead_index)]
            ref = max(pool, key=lambda i: abs(phi[i]) * hnorm[i]) if pool else None
        others = [i for i in range(len(terms)) if i not in (k, ref) and hnorm[i] > 0]
        basis = orthonormal_basis(Hunit[:, others])
        substitute = None
        if hnorm[k] == 0:
            s_in = s_sub = 0.0
        else:
            hk = Hunit[:, k]
            rk = residual(basis, hk)
            s_in = float(np.linalg.norm(rk))
            s_sub = s_in
            if Lunit.shape[1]:
                RL = residual(basis, Lunit)
                rho = np.linalg.norm(RL, axis=0)
                valid = np.flatnonzero(rho >= tau_distinguish)
                if valid.size:
                    q = RL[:, valid] / rho[valid]
                    coef = q.T @ rk
                    approx = np.sqrt(np.clip(s_in ** 2 - coef ** 2, 0.0, None))
                    order = np.argsort(approx)
                    cand = set(order[:N_CANDIDATES].tolist())
                    cand |= set(np.flatnonzero(approx < 1e-6).tolist())
                    for c in sorted(cand):
                        m = valid[c]
                        b2 = orthonormal_basis(np.column_stack([Hunit[:, others], Lunit[:, m]]))
                        s_m = float(np.linalg.norm(residual(b2, hk)))
                        if s_m < s_sub:
                            s_sub, substitute = s_m, m
        c_k = float(contribution[k])
        u_drop, u_sub = c_k * s_in, c_k * s_sub
        reasons = []
        if hnorm[k] == 0:
            reasons.append("term is zero over the sample")
        elif s_in < tau_distinguish:
            reasons.append("collinear with the other skeleton terms")
        elif s_sub < tau_distinguish:
            reasons.append("collinear with the other skeleton terms plus one library alternative")
        if hnorm[k] > 0:
            if u_drop < tau_detect:
                reasons.append("unique contribution below TAU_DETECT (term can be dropped)")
            elif u_sub < tau_detect:
                reasons.append("contribution after substitution below TAU_DETECT "
                               "(term can be replaced)")
        identifiable = bool(s_sub >= tau_distinguish and u_sub >= tau_detect)
        within_ok.append(bool(s_in >= tau_distinguish and u_drop >= tau_detect))
        sub_info = None
        if substitute is not None:
            pos, e = alt_meta[substitute]
            sub_info = {"term": monomial_text(e, species), "position": pos}
        out_terms.append({
            "term": text(k),
            "position": terms[k]["position"],
            "lead": terms[k]["lead"],
            "coefficient": terms[k]["phi"],
            "reference_term": None if ref is None else
            {"term": text(ref), "position": terms[ref]["position"]},
            "contribution": _finite(c_k),
            "distinguishability_within_skeleton": _finite(s_in),
            "distinguishability": _finite(s_sub),
            "closest_substitute": sub_info,
            "detectability_drop": _finite(u_drop),
            "detectability": _finite(u_sub),
            "identifiable": identifiable,
            "reasons": reasons,
        })

    within = all(within_ok)

    # Brun et al. (2001): collinearity index of the skeleton parameters (numerator terms and
    # non-lead denominator terms), on column-normalized sensitivities.
    params = list(range(lead_index)) + (list(range(lead_index + 1, len(terms))) if rational else [])
    if params and all(hnorm[i] > 0 for i in params):
        smin = float(np.linalg.svd(Hunit[:, params], compute_uv=False)[-1])
        gamma = 1.0 / smin if smin > 0 else float("inf")
    else:
        gamma = float("inf")

    identifiable = all(t["identifiable"] for t in out_terms)
    return {
        "skeleton": sk.text,
        "n_parameters": len(sk.parameters),
        "rational": rational,
        "rows": n,
        "library_degree": degree,
        "library_alternatives": len(alt_meta),
        "consistency_residual": _finite(consistency),
        "terms": out_terms,
        "identifiable": identifiable,
        "verdict": "identifiable" if identifiable else "not identifiable",
        "non_identifiable_terms": [t["term"] + (" (denominator)" if t["position"] == "denominator"
                                                else "") for t in out_terms if not t["identifiable"]],
        "alternatives": {
            "within_skeleton_only": {"identifiable": within},
            "brun": {
                "collinearity_index": _finite(gamma),
                "identifiable_gamma_15": bool(gamma <= BRUN_GAMMA_CRIT),
                "identifiable_gamma_precision": bool(gamma <= 1.0 / tau_distinguish),
            },
        },
    }


# ---------------------------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------------------------


def stratum_a_models() -> list[dict]:
    return [m for m in json.loads(MODELS_PATH.read_text())["models"] if m["stratum"] == "A"]


def _count(rows: Iterable[dict], key) -> dict:
    rows = list(rows)
    out = {"overall": sum(1 for r in rows if key(r))}
    for cls in ("mass_action", "saturating"):
        out[cls] = sum(1 for r in rows if r["kinetic_class"] == cls and key(r))
    return out


def assess_sample(sample: Path) -> dict:
    manifest_hash = _manifest_hash()
    meta = json.loads((sample / "meta.json").read_text())
    if meta.get("manifest_hash") != manifest_hash:
        raise SystemExit(f"sample manifest_hash {meta.get('manifest_hash')} differs from data/ "
                         f"{manifest_hash}")
    models = stratum_a_models()
    rows_out, errors = [], []
    model_rows, replicates = {}, {}
    for model in models:
        mid = model["model_id"]
        data = np.load(sample / f"{mid}.npz")
        names = [str(s) for s in data["species"]]
        if names != list(model["dynamic_species"]):
            raise SystemExit(f"{mid}: sample species {names} differ from dynamic_species")
        X, dXdt = data["X"], data["dXdt"]
        R, M, S = X.shape
        model_rows[mid] = R * M
        replicates[mid] = R
        flat_x = X.reshape(-1, S)
        for eq in model["equations"]:
            j = names.index(eq["variable"])
            base = {"model_id": mid, "variable": eq["variable"],
                    "kinetic_class": eq["kinetic_class"]}
            try:
                result = assess_equation(eq["deposited_rhs"], names, flat_x,
                                         dXdt[..., j].reshape(-1))
            except Exception as exc:  # recorded; the equation then has no verdict
                errors.append(f"{mid}:{eq['variable']}: {exc}")
                rows_out.append({**base, "identifiable": None, "verdict": None,
                                 "error": str(exc)})
                continue
            rows_out.append({**base, **result})

    scored = [r for r in rows_out if r["verdict"] is not None]
    totals = _count(rows_out, lambda r: True)
    m292 = meta["models"].get("BIOMD0000000292", {})
    n292 = sum(1 for r in scored if r["model_id"] == "BIOMD0000000292" and r["identifiable"])
    note_292 = (f"BIOMD0000000292 (3 equations) counted on {model_rows.get('BIOMD0000000292')} "
                f"rows: {m292.get('replicates')} replicates x {meta['M']} times, "
                f"{m292.get('draws')} draws, {m292.get('failures')} integration failures; "
                f"{n292} of its 3 equations identifiable")
    alt = {
        "within_skeleton_only": _count(
            scored, lambda r: r["alternatives"]["within_skeleton_only"]["identifiable"]),
        "brun_gamma_15": _count(
            scored, lambda r: r["alternatives"]["brun"]["identifiable_gamma_15"]),
        "brun_gamma_precision": _count(
            scored, lambda r: r["alternatives"]["brun"]["identifiable_gamma_precision"]),
    }
    return {
        "command": f".venv/bin/python -m srcontrol.identifiability --sample {sample_arg(sample)}",
        "definition": "docs/identifiability.md",
        "manifest_hash": manifest_hash,
        "sample": {
            "path": sample_arg(sample),
            "name": sample.name,
            "P": meta["P"], "N": meta["N"], "M": meta["M"], "seed": meta["seed"],
            "manifest_hash": meta["manifest_hash"],
            "replicates_kept": replicates,
            "rows": model_rows,
            "BIOMD0000000292": {"replicates": m292.get("replicates"), "draws": m292.get("draws"),
                                "failures": m292.get("failures"),
                                "rows": model_rows.get("BIOMD0000000292")},
        },
        "thresholds": {"TAU_DISTINGUISH": TAU_DISTINGUISH, "TAU_DETECT": TAU_DETECT,
                       "BRUN_GAMMA_CRIT": BRUN_GAMMA_CRIT, "reasoning": THRESHOLD_REASONING},
        "n_equations": len(rows_out),
        "n_with_verdict": len(scored),
        "errors": errors,
        "counts": {
            "identifiable": _count(scored, lambda r: r["identifiable"]),
            "totals": totals,
            "row_count_note": note_292,
        },
        "alternative_counts": alt,
        "equations": rows_out,
    }


def sample_arg(sample: Path) -> str:
    try:
        return str(sample.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(sample)


def _resolve_out(out: str | None, sample: Path) -> Path:
    if out is None:
        return OUT_ROOT / sample.name / "identifiability.json"
    path = Path(out) if Path(out).is_absolute() else (Path.cwd() / out)
    path = path.resolve()
    if RUNS_DIR.resolve() not in path.parents:
        raise SystemExit(f"--out must be under {RUNS_DIR}; got {path}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m srcontrol.identifiability", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True, help="sample directory (runs/samples/<name>)")
    parser.add_argument("--out", help="output JSON path under runs/ "
                                      "(default runs/identifiability/<sample name>/identifiability.json)")
    args = parser.parse_args(argv)
    sample = Path(args.sample)
    if not (sample / "meta.json").is_file():
        parser.error(f"no meta.json in {sample}")
    out = _resolve_out(args.out, sample)
    result = assess_sample(sample)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    c, tot = result["counts"]["identifiable"], result["counts"]["totals"]
    print(f"manifest_hash {result['manifest_hash']}")
    print(f"verdicts {result['n_with_verdict']}/{result['n_equations']}")
    print(f"identifiable {c['overall']}/{tot['overall']}, mass_action "
          f"{c['mass_action']}/{tot['mass_action']}, saturating {c['saturating']}/{tot['saturating']}")
    print(result["counts"]["row_count_note"])
    for name, cnt in result["alternative_counts"].items():
        print(f"alternative {name}: {cnt['overall']}/{tot['overall']}, mass_action "
              f"{cnt['mass_action']}, saturating {cnt['saturating']}")
    for r in result["equations"]:
        if r["verdict"] != "identifiable":
            print(f"not identifiable: {r['model_id']} {r['variable']}: "
                  f"{r.get('non_identifiable_terms', r.get('error'))}")
    for e in result["errors"]:
        print(f"error: {e}")
    print(f"wrote {sample_arg(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
