"""perturb-e control candidate summary: V5lex counts, criterion margins and target-error structure.

    .venv/bin/python -m srcontrol.perturb_e_summary

Reads, per round-1 candidate (fd2-t2, fd8-t2, fd6-t2):
  runs/perturb-e/control/v5lex/scores.json            V5lex rows (srcontrol.perturb_e_v5lex score)
  runs/perturb-e/control/<c>/target_error_structure.json  per-pair e, lag-1, first/last shares
  runs/perturb-e/control/source/s8000j/meta.json      draws / failures / replicates per model
Round 2, per candidate fd8-m201, fd6-m201:
  runs/perturb-e/control/v5lex/m201/scores.json       V5lex rows (perturb_e_v5lex score-m201)
  runs/perturb-e/control/<c>/target_error_structure.json  as above, rows t_2..t_200
  runs/perturb-e/control/m201/source/s8000j/meta.json draws / failures / replicates (N = 20)
and writes runs/perturb-e/control/summary.json with one row per candidate of both rounds. It runs
no fit and no scoring; it reads no deposited equation. The sha256 of this script, the V5lex wrapper
and the V5lex module files (srcontrol.perturb_e_v5lex.current_sha256) is recorded in summary.json.

Target-error structure: median e overall and per kinetic class, count of pairs with e <= 0.05,
median share of the squared residual at the first and last retained times (read against 1/99 on
rows t_2..t_100, 1/199 on rows t_2..t_200), and the count of pairs with negative lag-1
autocorrelation within a replicate.

Criterion margin: pooled count minus (bar - 1), as srcontrol.perturb_d_v5lex.summarize_config; a
bar is cleared at margin >= 1.
"""
from __future__ import annotations

import json
import statistics
import sys

import srcontrol.perturb_d_v5lex as v5
import srcontrol.perturb_e_v5lex as ve
from srcontrol.recovery import REPO_ROOT

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules

CONTROL = REPO_ROOT / "runs" / "perturb-e" / "control"
SUMMARY = CONTROL / "summary.json"
ORDER = {"fd2-t2": 2, "fd8-t2": 8, "fd6-t2": 6}
ORDER_M201 = {"fd8-m201": 8, "fd6-m201": 6}
EVEN_SPREAD = 1 / 99
# per round: V5lex scores file, generator source directory, replicates per model
ROUNDS = {
    "round1": {"order": ORDER, "scores": ve.V5_OUT / "scores.json",
               "source": CONTROL / "source", "replicates": 40},
    "round2": {"order": ORDER_M201, "scores": ve.V5_OUT_M201 / "scores.json",
               "source": CONTROL / "m201" / "source", "replicates": 20},
}


def structure(c: str) -> dict:
    doc = json.loads((CONTROL / c / "target_error_structure.json").read_text())
    pp = doc["per_pair"]
    if len(pp) != 111:
        raise SystemExit(f"{c}: {len(pp)} pairs in target_error_structure.json")

    def med(rows, f):
        vals = [r[f] for r in rows if r[f] is not None]
        return statistics.median(vals) if vals else None

    times = doc["row_set"]["times_per_replicate"]
    even = {99: EVEN_SPREAD, 199: 1 / 199}[times]
    rule = {99: "1/99 on rows t_2..t_100",
            199: "1/199 on rows t_2..t_200"}[times]
    out = {"source": v5.rel(CONTROL / c / "target_error_structure.json"),
           "rows_per_equation": doc["row_set"]["rows_per_equation"],
           "even_spread_reference": even,
           "even_spread_reference_rule": rule}
    for kc in ("overall", "mass_action", "saturating"):
        sub = [r for r in pp if kc == "overall" or r["kinetic_class"] == kc]
        out[kc] = {
            "n": len(sub),
            "median_e": med(sub, "e"),
            "count_e_le_0.05": sum(r["e"] <= 0.05 for r in sub),
            "median_share_first": med(sub, "residual_ss_share_t0"),
            "median_share_last": med(sub, "residual_ss_share_tM"),
            "median_share_first_over_even_spread": med(sub, "residual_ss_share_t0") / even,
            "count_lag1_neg": sum(r["residual_lag1_autocorr"] is not None
                                  and r["residual_lag1_autocorr"] < 0 for r in sub),
            "count_lag1_available": sum(r["residual_lag1_autocorr"] is not None for r in sub),
        }
    return out


def draws(source=CONTROL / "source", replicates: int = 40) -> dict:
    """Draws / failures / replicates for every (sample, model) with a failure; the candidates of
    one round share these samples (they differ only in the target)."""
    out = {}
    for s in v5.SAMPLES:
        meta = json.loads((source / s / "meta.json").read_text())
        for mid, m in meta["models"].items():
            if m["replicates"] != replicates or m["shortfall"] != 0:
                raise SystemExit(f"{s} {mid}: replicates {m['replicates']} shortfall {m['shortfall']}")
            if m["failures"]:
                out.setdefault(mid, {})[s] = {
                    "draws": m["draws"], "failures": m["failures"],
                    "replicates": m["replicates"],
                    "failed_draw_indices": m["failed_draw_indices"],
                    "draw_stream": m["draw_stream"]}
    return out


def main() -> int:
    rec1 = v5.data_provenance()
    scores, by_id, fails, todo = {}, {}, {}, []
    for rnd, spec in ROUNDS.items():
        scores[rnd] = json.loads(spec["scores"].read_text())
        ids = {r["config_id"]: r for r in scores[rnd]["rows"]}
        if set(ids) != set(spec["order"]):
            raise SystemExit(f"{v5.rel(spec['scores'])} rows {sorted(ids)} != "
                             f"{sorted(spec['order'])}")
        by_id.update(ids)
        fails[rnd] = draws(spec["source"], spec["replicates"])
        todo += [(rnd, c, p) for c, p in spec["order"].items()]
    if any(scores[x][k] != scores["round1"][k] for x in scores for k in ("criteria", "tau")):
        raise SystemExit("criteria or tau differ between rounds")
    rows = []
    for rnd, c, p in todo:
        r = by_id[c]
        runs = [m for pool in r["members"].values() for part in pool["pools"]
                for m in part["members"]]
        member_runs = sorted({(m["run"].replace("/fits-bm/", "/fits/"), m["random_state"],
                               m["sample_seed"]) for m in runs})
        if len(member_runs) != 12:
            raise SystemExit(f"{c}: {len(member_runs)} member runs")
        per = r["v5lex"]["per_sample"]
        if any(per[s][k] is None for s in v5.SAMPLES for k in ("mass_action", "saturating")):
            raise SystemExit(f"{c}: null per-sample count")
        pooled = r["v5lex"]["pooled"]
        rows.append({
            "config_id": c, "round": rnd, "p": p, "M": r["M"], "N": r["N"], "P": r["P"],
            "d": r["d"],
            "rows_per_equation": r["rows_per_equation"], "pairs": r["pairs"],
            "member_runs": [{"run": a, "random_state": b, "sample_seed": s}
                            for a, b, s in member_runs],
            "v5lex": {"per_sample": per, "pooled": pooled,
                      "fraction": r["v5lex"]["fraction"],
                      "denominator": r["v5lex"]["denominator"],
                      "classes": r["v5lex"]["classes"]},
            "satisfies": r["satisfies"],
            "shortfall_to_bar": {k: max(0, v5.BARS[k] - pooled[k]) for k in v5.BARS},
            "criterion_margin": r["criterion_margin"],
            "draws_failures_replicates": fails[rnd],
            "target_error_structure": structure(c),
            "score_sources": r["sources"],
        })
    passing = [r["config_id"] for r in rows if r["satisfies"]]
    doc = {
        "command": ".venv/bin/python -m srcontrol.perturb_e_summary",
        "written_at_utc": v5.now_utc(),
        "definitions": __doc__,
        "data_provenance": rec1, "script_sha256": ve.current_sha256(),
        "scores_file": {x: v5.rel(ROUNDS[x]["scores"]) for x in ROUNDS},
        "scores_written_at_utc": {x: scores[x]["written_at_utc"] for x in ROUNDS},
        "criteria": scores["round1"]["criteria"], "tau": scores["round1"]["tau"],
        "n_rows": len(rows), "rows": rows,
        "n_candidates_satisfying": len(passing), "candidates_satisfying": passing,
    }
    v5.write_json(SUMMARY, doc)
    for r in rows:
        v = r["v5lex"]["pooled"]
        te = r["target_error_structure"]
        print(f"{r['config_id']:7s} p={r['p']} V5lex {v['mass_action']}/{v['saturating']} "
              f"satisfies {r['satisfies']} criterion margin {r['criterion_margin']} median e "
              f"{te['overall']['median_e']:.3g}/{te['mass_action']['median_e']:.3g}/"
              f"{te['saturating']['median_e']:.3g}", flush=True)
    print(f"candidates satisfying the criteria: {len(passing)} {passing}; failures {json.dumps({rnd: {k: {s: (x['draws'], x['failures']) for s, x in v.items()} for k, v in f.items()} for rnd, f in fails.items()})}; wrote {v5.rel(SUMMARY)}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
