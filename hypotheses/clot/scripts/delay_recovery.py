"""Part 1, step 2 (published model): whether PySR recovers the published structure de novo, and at
which delay.

    <python> hypotheses/clot/scripts/delay_recovery.py

Reads hypotheses/clot/data/pysr_delay.json (run_pysr.py delay) and published_model.json. In the
v' equation the published structure is v' = c1 u(t - tau) + c2 v with c1 = k1/k3, c2 = -1/k3 and
tau = k2. PySR has no delay operator, so the delay arm offered the search a thrombin column already
shifted by tau = 0, 1, ..., 24 min, on three records per donor: synthetic (the published model with
the donor's published k1, k2, k3, common convention), synthetic_q (the same rounded to 1/64 mm)
and measured. For each record and donor:

  recovery    the delays at which a front member has exactly the monomials u and v, its loss,
              coefficients and rank on the front by PySR's score
  tau*        the delay at which that member has the lowest loss (the search's own objective);
              k3 = -1/c2 and k1 = c1 k3 from its coefficients; R-squared of the member integrated
              with the delayed input against the record
  refined     k1, k2, k3 fitted to the record's trajectory from (c1 k3, tau*, -1/c2) by least
              squares (common convention), with the R-squared of the refined model
  delay-free  at tau = 0, every front member integrated with its PySR coefficients and, separately,
              refitted to the record (clot_common.refit from its PySR coefficients): the best
              R-squared of each, against the record

Writes hypotheses/clot/data/delay_recovery.json.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

import clot_common as C
from run_pysr import record
from structures import expand

PUBLISHED = C.sort_monomials([(0, 1, 0), (0, 0, 1)])


def refine(d: dict, i: int, y_obs: np.ndarray, p0) -> dict:
    t, u = d["t"], d["u"][i]

    def resid(p):
        return C.simulate_published(p[0], p[1], p[2], t, t, u) - y_obs
    res = least_squares(resid, p0, bounds=([-np.inf, 0.0, 1e-3], [np.inf, np.inf, np.inf]), method="trf",
                        x_scale=[0.01, 1.0, 1.0], diff_step=1e-6, ftol=1e-14, xtol=1e-14, gtol=1e-14,
                        max_nfev=2000)
    k1, k2, k3 = (float(x) for x in res.x)
    return {"k1": k1, "k2": k2, "k3": k3, "status": int(res.status),
            "r2": C.r_squared(y_obs, C.simulate_published(k1, k2, k3, t, t, u))}


def analyse(d: dict, i: int, kind: str, runs: list[dict]) -> dict:
    t, u = d["t"], d["u"][i]
    y_obs = record(d, i + 1, kind)
    v, _ = C.rate_and_acceleration(t, y_obs)
    by_tau = []
    delay_free = {"discovered": None, "refitted": None}
    for run in sorted(runs, key=lambda r: r["tau"]):
        tau = run["tau"]
        inp = C.Input(t, u, delay=tau)
        rows = np.column_stack([y_obs, v, inp.sample(t)])
        ranked = sorted(run["front"], key=lambda m: m["score"], reverse=True)
        entry = {"tau": tau, "front_min_loss": min(m["loss"] for m in run["front"]), "published_structure": None}
        for m in run["front"]:
            monos, coef, _ = expand(m["sympy"], rows)
            key = C.sort_monomials(monos) if monos else ()
            if key == PUBLISHED:
                c = dict(zip(key, coef))
                entry["published_structure"] = {
                    "loss": m["loss"], "complexity": m["complexity"], "equation": m["equation"],
                    "c_u": c[(0, 0, 1)], "c_v": c[(0, 1, 0)],
                    "score_rank": 1 + ranked.index(m), "front_size": len(ranked)}
            if tau == 0 and key:
                field = C.PolyField(key, inp)
                r2 = C.r_squared(y_obs, field.simulate(coef, t))
                if delay_free["discovered"] is None or r2 > delay_free["discovered"]["r2"]:
                    delay_free["discovered"] = {"structure": C.structure_name(key), "equation": m["equation"],
                                                "r2": r2}
                if not C.is_inert(key):
                    rf = C.refit(field, coef, t, y_obs)
                    if delay_free["refitted"] is None or rf["r2"] > delay_free["refitted"]["r2"]:
                        delay_free["refitted"] = {"structure": C.structure_name(key), "r2": rf["r2"], "c": rf["c"]}
        by_tau.append(entry)

    found = [e for e in by_tau if e["published_structure"]]
    out = {"donor": i + 1, "record": kind,
           "published": {"k1": float(d["k1"][i]), "k2": float(d["k2"][i]), "k3": float(d["k3"][i])},
           "delays_with_published_structure": [e["tau"] for e in found], "by_tau": by_tau,
           "delay_free": delay_free, "tau_star": None, "at_tau_star": None, "refined": None}
    if found:
        best = min(found, key=lambda e: e["published_structure"]["loss"])
        ps = best["published_structure"]
        k3 = -1.0 / ps["c_v"]
        k1 = ps["c_u"] * k3
        field = C.PolyField(PUBLISHED, C.Input(t, u, delay=best["tau"]))
        r2 = C.r_squared(y_obs, field.simulate([ps["c_v"], ps["c_u"]], t))
        out["tau_star"] = best["tau"]
        out["at_tau_star"] = {**ps, "k1": k1, "k3": k3, "r2": r2}
        if k3 > 0:
            out["refined"] = refine(d, i, y_obs, [k1, float(best["tau"]), k3])
    return out


def main() -> int:
    d = C.load_data()
    runs = C.read_json(C.DATA / "pysr_delay.json")["runs"]
    results = []
    for kind in ("synthetic", "synthetic_q", "measured"):
        for i in range(C.N_DONORS):
            r = analyse(d, i, kind, [x for x in runs if x["record"] == kind and x["donor"] == i + 1])
            results.append(r)
            ref = r["refined"] or {}
            print(f"{kind:12s} donor {i + 1:2d}  u,v at tau {r['delays_with_published_structure']}  "
                  f"tau* {r['tau_star']} (k2 {r['published']['k2']:.2f})  "
                  f"refined k1 {ref.get('k1', float('nan')):.5f} k2 {ref.get('k2', float('nan')):.3f} "
                  f"k3 {ref.get('k3', float('nan')):.3f} R2 {ref.get('r2', float('nan')):.6f}  "
                  f"delay-free best R2 discovered {r['delay_free']['discovered']['r2']:.4f} "
                  f"refitted {r['delay_free']['refitted']['r2']:.4f} ({r['delay_free']['refitted']['structure']})",
                  flush=True)
    C.write_json(C.DATA / "delay_recovery.json", {
        "source": "pysr_delay.json", "published_structure": "v' = c1 u(t - tau) + c2 v; c1 = k1/k3, c2 = -1/k3",
        "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
