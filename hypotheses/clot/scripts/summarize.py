"""Summarise parts 1 and 2 and write the per-donor trajectories drawn by the figure.

    <python> hypotheses/clot/scripts/summarize.py

Reads hypotheses/clot/data/published_model.json, delay_recovery.json, structures.json and
refits.json. Writes

  summary.json    published_model (part 1): published-model R-squared, de novo re-estimation,
                  structure recovery with a delayed input; alternatives (part 2): counts,
                  adequacy as discovered, donor counts N after the per-donor refit, the structures
                  and classes holding on at least 6 of 10 donors, the split by whether a structure
                  carries the thrombin term, the reference structures, the minimal holding
                  structures (holding, with no proper sub-structure that holds), whether each
                  holding structure keeps the sign of every coefficient (and of every thrombin
                  coefficient) on all donors where it is adequate; for each holding
                  structure that carries u, the same structure without its u terms (per-donor
                  R-squared and N); for each candidate below, its per-donor table, identifiability,
                  and its R-squared when refitted to each donor's synthetic record (the published
                  model's own output); the same counts at the stricter margin 0.01 (N_strict)
  donor_fits.json per donor: time, measured TEG, the published model (common convention) and
                  the candidates, refitted to that donor, with R-squared values and coefficients
                  (read by figures/mpl/make_figures.py)

The candidates are the structures with the largest N that have the fewest terms (with N = 10 and
three terms, these have as many free coefficients per donor as the published model has
parameters), ordered by mean R-squared over the ten donors; the first is the lead.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

import clot_common as C
from run_pysr import record


def part1(pub: dict, rec: dict) -> dict:
    donors = []
    for p in pub["donors"]:
        e = p["reestimated"]
        donors.append({
            "donor": p["donor"], "published": p["published"], "r2_published": p["r2_published"],
            "reestimated": {cv: {k: e[cv][k] for k in ("k1", "k2", "k3", "r2")} for cv in e},
            "relative_difference_common": {k: (e["common"][k] - p["published"][k]) / p["published"][k]
                                           for k in ("k1", "k2", "k3")},
        })
    recovery = {}
    for kind in ("synthetic", "synthetic_q", "measured"):
        rows = []
        for r in (x for x in rec["results"] if x["record"] == kind):
            ref = r["refined"] or {}
            rows.append({
                "donor": r["donor"], "k2_published": r["published"]["k2"],
                "delays_with_published_structure": r["delays_with_published_structure"],
                "tau_star": r["tau_star"],
                "pysr_member_at_tau_star": None if r["at_tau_star"] is None else {
                    k: r["at_tau_star"][k] for k in ("k1", "k3", "r2", "score_rank", "front_size", "equation")},
                "refined": ref or None,
                "refined_relative_difference": None if not ref else {
                    k: (ref[k] - r["published"][k]) / r["published"][k] for k in ("k1", "k2", "k3")},
                "delay_free_best_r2_discovered": r["delay_free"]["discovered"]["r2"],
                "delay_free_best_r2_refitted": r["delay_free"]["refitted"]["r2"],
                "delay_free_best_structure_refitted": r["delay_free"]["refitted"]["structure"],
            })
        found = [x for x in rows if x["tau_star"] is not None]
        recovery[kind] = {
            "donors_with_published_structure": len(found),
            "abs_tau_star_minus_k2": [abs(x["tau_star"] - x["k2_published"]) for x in found],
            "max_abs_refined_relative_difference": max(
                (max(abs(v) for v in x["refined_relative_difference"].values()) for x in found
                 if x["refined_relative_difference"]), default=None),
            "donors": rows,
        }
    r2p = [p["r2_published"]["common"] for p in pub["donors"]]
    return {"r2_published_common_range": [min(r2p), max(r2p)], "donors": donors, "structure_recovery": recovery}


def best_refit(field: C.PolyField, starts: list, t, y_obs) -> dict:
    fits = [C.refit(field, c0, t, y_obs) for c0 in starts]
    return max(fits, key=lambda f: f["r2"])


def mimicry(d: dict, r: dict) -> list[float]:
    """R-squared of structure r refitted to each donor's synthetic record (the published model
    with the donor's published k1, k2, k3): whether the delay-free structure reproduces the delayed
    model's own output. Starts: the derivative fit on the synthetic record and r's refit on the
    measured record."""
    t, key, out = d["t"], C.sort_monomials(r["monomials"]), []
    for i in range(C.N_DONORS):
        y_syn = record(d, i + 1, "synthetic")
        field = C.PolyField(key, C.Input(t, d["u"][i]))
        v, acc = C.rate_and_acceleration(t, y_syn)
        out.append(best_refit(field, [C.derivative_fit(field, y_syn, v, d["u"][i], acc), r["fits"][i]["c"]],
                              t, y_syn)["r2"])
    return out


def without_thrombin(r: dict, by_key: dict, reduced_fits: dict) -> dict:
    """The same structure with its thrombin terms removed: per-donor R-squared from refits.json,
    as a discovered structure or as a reduction refitted by refit.py."""
    key = C.sort_monomials(r["monomials"])
    reduced = tuple(m for m in key if m[2] == 0)
    if not reduced or C.is_inert(reduced):
        return {"structure": C.structure_name(reduced) if reduced else "", "inert": True}
    if reduced in by_key:
        fits, source = by_key[reduced]["fits"], by_key[reduced]["id"]
    else:
        fits, source = reduced_fits[reduced]["fits"], "reduction"
    r2 = [f["r2"] for f in fits]
    full = [f["r2"] for f in r["fits"]]
    return {"structure": C.structure_name(reduced), "source": source, "r2": r2,
            "N": sum(f["adequate"] for f in fits),
            "max_r2_gain_from_thrombin_terms": max(a - b for a, b in zip(full, r2))}


def sign_pattern(r: dict) -> dict:
    """Per term, the signs of its refitted coefficient on the donors where r is adequate."""
    return {C.monomial_name(m): sorted({int(np.sign(f["c"][k])) for f in r["fits"] if f["adequate"]})
            for k, m in enumerate(r["monomials"])}


def consistent(pattern: dict, thrombin_only: bool = False) -> bool:
    """Every term (or every thrombin term) keeps one sign on all donors where the structure is
    adequate: the structure asserts the same mechanism on every donor."""
    return all(len(s) == 1 for name, s in pattern.items() if not thrombin_only or "u" in name)


def identifiability(field: C.PolyField, c, t) -> dict:
    """Conditioning of the coefficient estimate at the refit: singular values of the trajectory
    sensitivities scaled by the coefficient magnitudes (d y / d log|c_k|)."""
    _, s = field.simulate_sens(c, t)
    js = s * np.abs(np.asarray(c))[None, :]
    sv = np.linalg.svd(js, compute_uv=False)
    cov = np.linalg.pinv(js.T @ js)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return {"condition_number": float(sv[0] / sv[-1]), "singular_values": [float(x) for x in sv],
            "max_abs_correlation": float(np.max(np.abs(corr - np.eye(len(c))))) if len(c) > 1 else 0.0}


def main() -> int:
    d = C.load_data()
    t = d["t"]
    pub = C.read_json(C.DATA / "published_model.json")
    rec = C.read_json(C.DATA / "delay_recovery.json")
    st = C.read_json(C.DATA / "structures.json")
    rf = C.read_json(C.DATA / "refits.json")
    by_id = {s["id"]: s for s in st["structures"]}
    res = rf["structures"]
    r2_pub = [p["r2_published"]["common"] for p in pub["donors"]]

    def n_strict(r: dict) -> int:
        """Donors on which r is within STRICT_MARGIN of the published model's R-squared."""
        return sum(f["r2"] >= r2_pub[i] - C.STRICT_MARGIN for i, f in enumerate(r["fits"]))

    # ---- part 2: counts and adequacy as discovered
    non_inert = [r for r in res if not r["inert"]]
    disc_ok = [s for s in st["structures"] if s["donors_adequate_as_discovered"]]
    hist = np.bincount([r["N"] for r in res], minlength=C.N_DONORS + 1).tolist()
    holding = sorted([r for r in res if r["N"] >= C.MAJORITY],
                     key=lambda r: (-r["N"], r["n_terms"], -np.mean([f["r2"] for f in r["fits"]])))

    classes = defaultdict(list)
    for r in res:
        classes[r["class"]].append(r)
    class_rows = []
    for name, rs in classes.items():
        best = sorted(rs, key=lambda r: (-r["N"], r["n_terms"]))[0]
        class_rows.append({"class": name, "structures": len(rs), "inert": sum(r["inert"] for r in rs),
                           "holding": sum(r["N"] >= C.MAJORITY for r in rs), "max_N": best["N"],
                           "best": best["id"], "best_name": best["name"],
                           "adequate_on_some_donor": sum(r["N"] >= 1 for r in rs)})
    class_rows.sort(key=lambda c: (-c["max_N"], -c["holding"], c["class"]))

    def split(rs):
        return {"structures": len(rs), "holding": sum(r["N"] >= C.MAJORITY for r in rs),
                "max_N": max((r["N"] for r in rs), default=0),
                "mean_N": float(np.mean([r["N"] for r in rs])) if rs else None,
                "N_histogram": np.bincount([r["N"] for r in rs], minlength=C.N_DONORS + 1).tolist()}

    per_donor = []
    for i in range(C.N_DONORS):
        ok = [r for r in res if r["fits"][i]["adequate"]]
        per_donor.append({"donor": i + 1, "structures_adequate": len(ok),
                          "classes_adequate": len({r["class"] for r in ok})})

    disc_ids = {s["id"] for s in disc_ok}
    # candidates: the largest N, then the fewest terms, ordered by mean R-squared (holding's order)
    ranked = sorted(res, key=lambda r: (-r["N"], r["n_terms"], -np.mean([f["r2"] for f in r["fits"]])))
    shown = [r for r in ranked if r["N"] == ranked[0]["N"] and r["n_terms"] == ranked[0]["n_terms"]]
    lead = shown[0]

    def candidate_table(r: dict) -> dict:
        key = C.sort_monomials(r["monomials"])
        rows = []
        for i, f in enumerate(r["fits"]):
            field = C.PolyField(key, C.Input(t, d["u"][i]))
            rows.append({"donor": i + 1, "c": f["c"], "r2": f["r2"],
                         "r2_published": pub["donors"][i]["r2_published"]["common"], "bar": f["bar"],
                         "adequate": f["adequate"], "start": f["start"],
                         "identifiability": identifiability(field, f["c"], t)})
        signs = {C.monomial_name(m): sorted({int(np.sign(f["c"][k])) for f in r["fits"]})
                 for k, m in enumerate(key)}
        return {"id": r["id"], "name": r["name"], "class": r["class"], "N": r["N"], "N_strict": n_strict(r),
                "n_terms": r["n_terms"], "samples_per_coefficient": len(t) / r["n_terms"], "coefficient_signs": signs,
                "published_model_mimicry_r2": mimicry(d, r), "donors": rows}

    by_key = {C.sort_monomials(r["monomials"]): r for r in res}
    reduced_fits = {C.sort_monomials(r["monomials"]): r for r in rf.get("reductions", [])}

    # minimal holding structures: holding, with no proper sub-structure that also holds
    hold_sets = {r["id"]: frozenset(map(tuple, r["monomials"])) for r in holding}
    minimal = []
    for r in holding:
        s = hold_sets[r["id"]]
        if not any(o < s for o in hold_sets.values()):
            minimal.append({"id": r["id"], "name": r["name"], "class": r["class"], "n_terms": r["n_terms"],
                            "N": r["N"], "N_strict": n_strict(r), "thrombin": r["thrombin"],
                            "signs": sign_pattern(r), "signs_consistent": consistent(sign_pattern(r)),
                            "holding_supersets": sum(o > s for o in hold_sets.values())})
    contains_minimal = {r["id"]: [m["id"] for m in minimal if hold_sets[m["id"]] <= hold_sets[r["id"]]]
                        for r in holding}
    strict = [r for r in res if n_strict(r) >= C.MAJORITY]
    strict_sets = {r["id"]: frozenset(map(tuple, r["monomials"])) for r in strict}
    minimal_strict = [r["id"] for r in strict if not any(o < strict_sets[r["id"]] for o in strict_sets.values())]

    summary = {
        "published_model": part1(pub, rec),
        "alternatives": {
            "runs": st["n_runs"], "front_members": st["n_front_members"], "structures": len(res),
            "inert": len(res) - len(non_inert), "carrying_thrombin": sum(r["thrombin"] for r in res),
            "classes": len(classes),
            "as_discovered": {
                "structures_adequate_on_own_donor": len(disc_ok),
                "classes": sorted({s["class"] for s in disc_ok}),
                "donors_reached": sorted({x for s in disc_ok for x in s["donors_adequate_as_discovered"]}),
                "mean_N_after_refit": {
                    "adequate_as_discovered": float(np.mean([r["N"] for r in non_inert if r["id"] in disc_ids])),
                    "not_adequate_as_discovered": float(np.mean([r["N"] for r in non_inert
                                                                 if r["id"] not in disc_ids]))},
            },
            "refit": {
                "N_histogram": hist,
                "holding": [{"id": r["id"], "name": r["name"], "class": r["class"], "n_terms": r["n_terms"],
                             "N": r["N"], "N_strict": n_strict(r), "thrombin": r["thrombin"],
                             "signs": sign_pattern(r), "signs_consistent": consistent(sign_pattern(r)),
                             **({"thrombin_signs_consistent": consistent(sign_pattern(r), thrombin_only=True)}
                                if r["thrombin"] else {}),
                             "donors_adequate": r["donors_adequate"],
                             "r2": [f["r2"] for f in r["fits"]],
                             "found_on_donors": by_id[r["id"]]["donors_found"],
                             "adequate_as_discovered_on": by_id[r["id"]]["donors_adequate_as_discovered"],
                             "contains_minimal": contains_minimal[r["id"]],
                             **({"without_thrombin": without_thrombin(r, by_key, reduced_fits)} if r["thrombin"] else {})}
                            for r in holding],
                "minimal_holding": minimal,
                "classes_holding": sorted({r["class"] for r in holding}),
                "classes": class_rows,
                "thrombin_split": {"carrying_u": split([r for r in res if r["thrombin"]]),
                                   "no_u": split([r for r in res if not r["thrombin"]])},
                "sign_consistency": {
                    "holding_no_u": [sum(consistent(sign_pattern(r)) for r in holding if not r["thrombin"]),
                                     sum(not r["thrombin"] for r in holding)],
                    "holding_carrying_u": [sum(consistent(sign_pattern(r)) for r in holding if r["thrombin"]),
                                           sum(r["thrombin"] for r in holding)],
                    "holding_carrying_u_thrombin_terms": [
                        sum(consistent(sign_pattern(r), thrombin_only=True) for r in holding if r["thrombin"]),
                        sum(r["thrombin"] for r in holding)],
                },
                "per_donor": per_donor,
            },
            "strict": {
                "margin": C.STRICT_MARGIN,
                "N_histogram": np.bincount([n_strict(r) for r in res], minlength=C.N_DONORS + 1).tolist(),
                "holding": len(strict), "holding_carrying_thrombin": sum(r["thrombin"] for r in strict),
                "classes_holding": sorted({r["class"] for r in strict}),
                "minimal_holding": [{"id": i, "name": next(r["name"] for r in strict if r["id"] == i)}
                                    for i in minimal_strict],
            },
            "references": [{"id": r["id"], "name": r["name"], "N": r["N"], "N_strict": n_strict(r),
                            "r2": [f["r2"] for f in r["fits"]]} for r in rf["references"]],
            "lead": lead["id"],
            "candidates": [candidate_table(r) for r in shown],
        },
    }
    C.write_json(C.DATA / "summary.json", summary)

    # ---- figure data: the published model and the figure candidates
    fig = {"t": [float(x) for x in t], "lead": lead["id"],
           "candidates": [{"id": r["id"], "name": r["name"], "class": r["class"], "N": r["N"]} for r in shown],
           "donors": []}
    for i in range(C.N_DONORS):
        row = {"donor": i + 1, "y": [float(x) for x in d["y"][i]],
               "published": {"y": pub["donors"][i]["y_published_common"],
                             "r2": pub["donors"][i]["r2_published"]["common"], **pub["donors"][i]["published"]},
               "candidates": {}}
        for r in shown:
            f = r["fits"][i]
            y = C.PolyField(C.sort_monomials(r["monomials"]), C.Input(t, d["u"][i])).simulate(f["c"], t)
            assert abs(C.r_squared(d["y"][i], y) - f["r2"]) < 1e-9
            row["candidates"][r["id"]] = {"y": [round(float(x), 6) for x in y], "r2": f["r2"], "c": f["c"]}
        fig["donors"].append(row)
    C.write_json(C.DATA / "donor_fits.json", fig)

    print(f"part 2: {len(res)} structures, N histogram {hist}; holding (N >= {C.MAJORITY}): {len(holding)} in "
          f"{len({r['class'] for r in holding})} classes; candidates "
          + ", ".join(f"{r['id']} {r['name']} (N {r['N']})" for r in shown))
    for r in holding[:40]:
        print(f"  {r['id']} N {r['N']:2d}  [{r['class']}]  {r['name']}")
    for c in class_rows[:30]:
        print(f"  class [{c['class']}] structures {c['structures']} holding {c['holding']} max N {c['max_N']}")
    print("thrombin split:", {k: {kk: v[kk] for kk in ('structures', 'holding', 'max_N', 'mean_N')}
                              for k, v in summary['alternatives']['refit']['thrombin_split'].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
