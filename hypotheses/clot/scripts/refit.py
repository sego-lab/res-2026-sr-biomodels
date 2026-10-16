"""Part 2, step 2 (alternative models): every distinct structure refitted to every donor's record.

    <python> hypotheses/clot/scripts/refit.py [--workers 8]

Reads hypotheses/clot/data/structures.json and published_model.json. The published model has
three parameters fitted per donor; here each discovered term structure is held fixed and its
coefficients are fitted per donor in the same way, by least squares between the integrated y and
the donor's measured TEG record (clot_common.refit: Levenberg-Marquardt, Jacobian from forward
sensitivities, integration at rtol = atol = 1e-6 inside the optimiser, at most 200 evaluations and
20 s per start; every reported R-squared is recomputed at rtol = atol = 1e-8). Starts, in order:

  derivative  linear least squares of the donor's estimated acceleration on the structure's
              monomials (the objective the symbolic regression itself fits)
  discovered  the discovered coefficients of the structure's best occurrence on this donor, or of
              its best occurrence on any donor when it was not found on this one
  transfer    second pass, only for donors still below the bar after the first two: the refitted
              coefficients of the donor where the structure fits best
  nested      third pass, after every structure has been through the first two: where a proper
              sub-structure (a structure whose terms are a subset of this one's) fits a donor
              better, its refitted coefficients with zeros for the extra terms. That start
              reproduces the sub-structure's trajectory exactly and is kept if the optimiser ends
              lower. A structure can always reproduce its sub-structures, so this pass removes
              local-optimum failures that would make a structure score below one of its own
              sub-structures; it repeats until no fit improves (at most 3 rounds).

The best R-squared per donor is kept. A donor is adequate when that R-squared is at least the
published model's R-squared (common convention) on the donor minus 0.05; N is the number of
adequate donors. An inert structure (every term carries v) holds y = 0.25 for every coefficient
set; it is scored at that trajectory without fitting.

Two reference structures are refitted the same way from the derivative start and from the
donor's published k1/k3 and -1/k3: the published structure without its delay, v' = c1 u + c2 v,
and the same with a constant, v' = c0 + c1 u + c2 v.

Last, the thrombin-free reduction of every structure that carries u and holds across donors (the
same structure without its u terms) is refitted where it leaves rest and was not itself discovered,
from the derivative fit and from the refitted coefficients of up to five parent structures on the
remaining terms (`reductions`; --reductions-only adds them to an existing refits.json).

Writes hypotheses/clot/data/refits.json.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

# One BLAS thread per process: the worker processes already occupy the cores.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

import clot_common as C  # noqa: E402

REFERENCES = {
    "published structure without delay": [(0, 1, 0), (0, 0, 1)],
    "published structure without delay, with constant": [(0, 0, 0), (0, 1, 0), (0, 0, 1)],
}

_G: dict = {}


def init() -> None:
    d = C.load_data()
    pub = C.read_json(C.DATA / "published_model.json")
    _G.update(d=d, bar=[p["r2_published"]["common"] - C.MARGIN for p in pub["donors"]])


def fit_structure(s: dict) -> dict:
    d, bar, t = _G["d"], _G["bar"], _G["d"]["t"]
    key = C.sort_monomials(s["monomials"])
    start_time = time.time()
    fits = []
    for i in range(C.N_DONORS):
        y_obs = d["y"][i]
        if C.is_inert(key):
            r2 = C.r_squared(y_obs, np.full_like(t, C.Y0))
            fits.append({"donor": i + 1, "r2": r2, "start": "none (inert)", "c": None, "status": None, "nfev": 0})
            continue
        field = C.PolyField(key, C.Input(t, d["u"][i]))
        v, acc = C.rate_and_acceleration(t, y_obs)
        starts = {"derivative": C.derivative_fit(field, y_obs, v, d["u"][i], acc)}
        starts.update(s["starts"](i) if callable(s.get("starts")) else _discovered_start(s, i))
        best = None
        for name, c0 in starts.items():
            r = C.refit(field, c0, t, y_obs)
            if best is None or r["r2"] > best["r2"]:
                best = {"donor": i + 1, **r, "start": name}
        fits.append(best)
    if not C.is_inert(key):
        ranked = sorted(range(C.N_DONORS), key=lambda i: fits[i]["r2"] - bar[i], reverse=True)
        c_best = fits[ranked[0]]["c"]
        for i in range(C.N_DONORS):
            if fits[i]["r2"] < bar[i] and i != ranked[0]:
                field = C.PolyField(key, C.Input(t, d["u"][i]))
                r = C.refit(field, c_best, t, d["y"][i])
                if r["r2"] > fits[i]["r2"]:
                    fits[i] = {"donor": i + 1, **r, "start": f"transfer from donor {ranked[0] + 1}"}
    for i, f in enumerate(fits):
        f["bar"] = bar[i]
        f["adequate"] = bool(f["r2"] >= bar[i])
    return {"id": s["id"], "name": C.structure_name(key), "monomials": [list(m) for m in key],
            "n_terms": len(key), "class": C.class_of(key), "inert": C.is_inert(key),
            "thrombin": C.carries_thrombin(key), "N": sum(f["adequate"] for f in fits),
            "donors_adequate": [f["donor"] for f in fits if f["adequate"]],
            "seconds": round(time.time() - start_time, 2), "fits": fits}


def fit_from(job: tuple) -> tuple:
    """One refit of structure `monos` to donor i from the start c0 (the nested pass). The start
    reproduces the sub-structure's trajectory exactly, so it is kept when the optimiser, which
    integrates at the looser fitting tolerance, ends at a point that scores lower at RTOL, ATOL."""
    sid, monos, i, c0, source = job
    d, t = _G["d"], _G["d"]["t"]
    field = C.PolyField(C.sort_monomials(monos), C.Input(t, d["u"][i]))
    fit = C.refit(field, c0, t, d["y"][i])
    r2_start = C.r_squared(d["y"][i], field.simulate(c0, t))
    if r2_start > fit["r2"]:
        fit = {**fit, "c": [float(x) for x in c0], "r2": r2_start, "kept_start": True}
    return sid, i, source, fit


def nested_jobs(results: list[dict]) -> list[tuple]:
    """(id, monomials, donor index, start, source id) wherever a proper sub-structure fits better."""
    keys = {r["id"]: frozenset(map(tuple, r["monomials"])) for r in results if not r["inert"]}
    by_id = {r["id"]: r for r in results}
    jobs = []
    for sid, s_key in keys.items():
        r = by_id[sid]
        subs = [by_id[tid] for tid, t_key in keys.items() if t_key < s_key]
        for i in range(C.N_DONORS):
            better = [x for x in subs if x["fits"][i]["r2"] > r["fits"][i]["r2"] + 1e-6]
            if not better:
                continue
            best = max(better, key=lambda x: x["fits"][i]["r2"])
            coef = dict(zip(map(tuple, best["monomials"]), best["fits"][i]["c"]))
            c0 = [coef.get(tuple(m), 0.0) for m in r["monomials"]]
            jobs.append((sid, r["monomials"], i, c0, best["id"]))
    return jobs


def apply_nested(results: list[dict], done: list[tuple]) -> int:
    by_id = {r["id"]: r for r in results}
    improved = 0
    for sid, i, source, fit in done:
        r = by_id[sid]
        if fit["r2"] > r["fits"][i]["r2"]:
            bar = r["fits"][i]["bar"]
            r["fits"][i] = {"donor": i + 1, **fit, "start": f"nested from {source}", "bar": bar,
                            "adequate": bool(fit["r2"] >= bar)}
            improved += 1
    for r in results:
        r["N"] = sum(f["adequate"] for f in r["fits"])
        r["donors_adequate"] = [f["donor"] for f in r["fits"] if f["adequate"]]
    return improved


def reductions(results: list[dict]) -> list[dict]:
    """The thrombin-free reduction (the structure without its u terms) of every holding structure
    that carries u, where that reduction leaves rest and was not itself discovered, with its parents."""
    known = {frozenset(map(tuple, r["monomials"])) for r in results}
    parents: dict[tuple, list] = {}
    for r in results:
        if r["thrombin"] and r["N"] >= C.MAJORITY:
            red = tuple(m for m in C.sort_monomials(r["monomials"]) if m[2] == 0)
            if red and not C.is_inert(red) and frozenset(red) not in known:
                parents.setdefault(red, []).append({"id": r["id"], "monomials": r["monomials"],
                                                    "c": [f["c"] for f in r["fits"]]})
    return [{"monomials": [list(m) for m in red], "parents": ps} for red, ps in sorted(parents.items())]


def fit_reduction(item: dict) -> dict:
    """Refit a reduction to every donor from the derivative fit and from each parent's refitted
    coefficients on the remaining terms (at most five parents, in id order)."""
    d, bar, t = _G["d"], _G["bar"], _G["d"]["t"]
    key = C.sort_monomials(item["monomials"])
    fits = []
    for i in range(C.N_DONORS):
        field = C.PolyField(key, C.Input(t, d["u"][i]))
        v, acc = C.rate_and_acceleration(t, d["y"][i])
        starts = {"derivative": C.derivative_fit(field, d["y"][i], v, d["u"][i], acc)}
        for p in item["parents"][:5]:
            coef = dict(zip(map(tuple, p["monomials"]), p["c"][i]))
            starts[f"parent {p['id']}"] = np.array([coef[m] for m in key])
        best = None
        for name, c0 in starts.items():
            r = C.refit(field, c0, t, d["y"][i])
            if best is None or r["r2"] > best["r2"]:
                best = {"donor": i + 1, **r, "start": name}
        best["bar"] = bar[i]
        best["adequate"] = bool(best["r2"] >= bar[i])
        fits.append(best)
    return {"name": C.structure_name(key), "monomials": [list(m) for m in key], "class": C.class_of(key),
            "parents": [p["id"] for p in item["parents"]], "N": sum(f["adequate"] for f in fits), "fits": fits}


def run_reductions(results: list[dict], pool) -> tuple[list[dict], float]:
    t0 = time.time()
    out = pool.map(fit_reduction, reductions(results), chunksize=1)
    print(f"reductions: {len(out)} refitted, {sum(r['N'] >= C.MAJORITY for r in out)} hold, "
          f"{time.time() - t0:.0f} s", flush=True)
    return out, round(time.time() - t0, 1)


def _discovered_start(s: dict, i: int) -> dict:
    here = [o for o in s.get("occurrences", []) if o["donor"] == i + 1]
    best = max(here, key=lambda o: o["r2"]) if here else s["best_discovered"]
    return {"discovered": np.asarray(best["coefficients"], float)}


def fit_reference(item: tuple[str, list]) -> dict:
    name, monos = item
    d = _G["d"]
    key = C.sort_monomials(monos)

    def published_start(i):
        k1, k3 = d["k1"][i], d["k3"][i]
        c = {(0, 0, 0): 0.0, (0, 1, 0): -1 / k3, (0, 0, 1): k1 / k3}
        return {"published k1/k3, -1/k3": np.array([c[m] for m in key])}
    r = fit_structure({"id": name, "monomials": [list(m) for m in key], "starts": published_start})
    r["id"] = f"reference: {name}"
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="refit only the first LIMIT structures (testing)")
    ap.add_argument("--reuse", action="store_true",
                    help="take the first two passes from the existing refits.json; run the nested pass only")
    ap.add_argument("--reductions-only", action="store_true",
                    help="add the thrombin-free reductions to the existing refits.json and change nothing else")
    a = ap.parse_args()
    st = C.read_json(C.DATA / "structures.json")
    structures = st["structures"][: a.limit] if a.limit else st["structures"]
    t0 = time.time()
    results = []
    nested = []
    if a.reductions_only:
        prev = C.read_json(C.DATA / "refits.json")
        with mp.get_context("spawn").Pool(a.workers, initializer=init) as pool:
            prev["reductions"], prev["seconds"]["reductions"] = run_reductions(prev["structures"], pool)
        C.write_json(C.DATA / "refits.json", prev)
        return 0
    with mp.get_context("spawn").Pool(a.workers, initializer=init) as pool:
        if a.reuse:
            prev = C.read_json(C.DATA / "refits.json")
            results, references = prev["structures"], prev["references"]
            assert [r["id"] for r in results] == [s["id"] for s in structures]
            seconds = {"passes_1_2": prev["seconds"] if not isinstance(prev["seconds"], dict)
                       else prev["seconds"]["passes_1_2"]}
        else:
            for k, r in enumerate(pool.imap_unordered(fit_structure, structures, chunksize=1), start=1):
                results.append(r)
                if k % 50 == 0 or k == len(structures):
                    print(f"{k}/{len(structures)} structures, {time.time() - t0:.0f} s", flush=True)
            references = pool.map(fit_reference, list(REFERENCES.items()))
            results.sort(key=lambda r: r["id"])
            seconds = {"passes_1_2": round(time.time() - t0, 1)}
        t1 = time.time()
        for rnd in range(1, 4):
            jobs = nested_jobs(results)
            if not jobs:
                break
            improved = apply_nested(results, pool.map(fit_from, jobs, chunksize=1))
            nested.append({"round": rnd, "jobs": len(jobs), "improved": improved})
            print(f"nested round {rnd}: {len(jobs)} refits, {improved} improved, {time.time() - t1:.0f} s", flush=True)
            if improved == 0:
                break
        seconds["nested"] = round(time.time() - t1, 1)
        reduced, seconds["reductions"] = run_reductions(results, pool)
    for r in references:
        print(r["id"], "N", r["N"], "R2", [round(f["r2"], 3) for f in r["fits"]])
    hist = np.bincount([r["N"] for r in results], minlength=C.N_DONORS + 1)
    over_budget = sum(f["status"] == -1 for r in results for f in r["fits"])
    print("structures by N (0..10):", hist.tolist(), f"; kept fits that stopped at the time budget: {over_budget}")
    C.write_json(C.DATA / "refits.json", {
        "source": "structures.json", "adequacy": st["adequacy"], "majority": C.MAJORITY,
        "method": "least squares on the integrated trajectory; Levenberg-Marquardt with forward-sensitivity "
                  f"Jacobian, x_scale jac, ftol = xtol = gtol = 1e-12, max_nfev 200 and {C.FIT_BUDGET:g} s per "
                  "start; starts derivative, discovered, transfer (second pass for donors below the bar), "
                  "nested (third pass, from the better-fitting sub-structure)",
        "integration": {"method": "LSODA (scipy odeint)", "hmax": C.HMAX, "rtol": C.RTOL, "atol": C.ATOL,
                        "fit_rtol": C.FIT_RTOL, "fit_atol": C.FIT_ATOL, "blowup": C.BLOWUP},
        "kept_fits_at_time_budget": over_budget, "nested_pass": nested,
        "seconds": seconds, "structures": results, "references": references, "reductions": reduced,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
