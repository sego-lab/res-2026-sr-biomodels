"""Case study BIOMD0000001023 Normal_cells: data, deposited model and returned alternatives.

    .venv/bin/python hypotheses/cancer/scripts/simulate_case.py

Reads hypotheses/cancer/data/unrecovered.json (extract_unrecovered.py) and the three m101-n40 samples
(runs/perturb-d/early/m101-n40/data/s8000{7,8,9}/BIOMD0000001023.npz). Reconstructs each
replicate's initial condition from the sample's draw stream (meta.json: SeedSequence(seed)
.spawn(20), child 9, x0 = base * (1 + U(-0.25, 0.25)), 40 kept draws, no failures) and checks a
scipy integration of the deposited model against the stored X. Then integrates, from the same
initial conditions, the system with the Normal_cells equation replaced by each sample's returned
model (Tumor_cells and Immune_cells equations deposited), on the observed window and on the
deposited horizon (30 days), and evaluates the right-hand sides on the sample's rows.
Imports neither pysr nor roadrunner. Writes hypotheses/cancer/data/case_1023.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sympy
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from srcontrol.recovery import symbol_table  # noqa: E402

MID = "BIOMD0000001023"
VAR = "Normal_cells"
SAMPLES = ("s80007", "s80008", "s80009")
DATA = ROOT / "runs/perturb-d/early/m101-n40/data"
OUT = ROOT / "hypotheses/cancer/data/case_1023.json"
RTOL, ATOL = 1e-11, 1e-13


def model():
    m = next(m for m in json.loads((ROOT / "data/models.json").read_text())["models"]
             if m["model_id"] == MID)
    return m


def rhs_funcs(species, exprs):
    syms = [symbol_table(species)[s] for s in species]
    loc = {s: symbol_table(species)[s] for s in species}
    fs = [sympy.lambdify(syms, sympy.sympify(e, locals=loc), modules="numpy") for e in exprs]

    def f(_t, x):
        return [float(g(*x)) for g in fs]

    def vec(X):
        return [np.broadcast_to(np.asarray(g(*X.T), float), X.shape[:1]) for g in fs]
    return f, vec


def x0s(meta, base):
    ds = meta["models"][MID]["draw_stream"]
    child = np.random.SeedSequence(ds["root_seed"]).spawn(ds["spawn_count"])[ds["child_index"]]
    rng = np.random.default_rng(child)
    kept = meta["models"][MID]["kept_draw_indices"]
    draws = [base * (1 + rng.uniform(-0.25, 0.25, size=base.size))
             for _ in range(max(kept) + 1)]
    return np.array([draws[i] for i in kept])


def integrate(f, x0, t_eval):
    sol = solve_ivp(f, (0.0, float(t_eval[-1])), x0, method="LSODA", t_eval=t_eval,
                    rtol=RTOL, atol=ATOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def main() -> int:
    m = model()
    species = list(m["dynamic_species"])
    dep = {q["variable"]: q["deposited_rhs"] for q in m["equations"]}
    base = np.array([1.0, 1.0, 1.22])  # SBML initialConcentration, data/models/BIOMD0000001023.xml
    pairs = {p["pool"]: p for p in json.loads(
        (ROOT / "hypotheses/cancer/data/unrecovered.json").read_text())["pairs"] if p["model_id"] == MID}
    f_dep, v_dep = rhs_funcs(species, [dep[s] for s in species])
    t_full = np.linspace(0.0, float(m["stop"]), 1601)
    t_win = t_full[:101]
    t_hor = t_full[::8]
    out = {"model_id": MID, "variable": VAR, "species": species, "base_x0": base.tolist(),
           "deposited": dep, "stop": m["stop"], "t_window": t_win.tolist(),
           "t_horizon": t_hor.tolist(), "samples": {}}
    for s in SAMPLES:
        z = np.load(DATA / s / f"{MID}.npz")
        meta = json.loads((DATA / s / "meta.json").read_text())
        assert [str(x) for x in z["species"]] == species
        X, Y, t = np.asarray(z["X"], float), np.asarray(z["dXdt"], float), np.asarray(z["t"])
        assert np.allclose(t, t_win[1:], rtol=0, atol=1e-12)
        X0 = x0s(meta, base)
        p = pairs[s]
        alt = p["returned"]["expr"]
        f_alt, v_alt = rhs_funcs(species, [alt if sp == VAR else dep[sp] for sp in species])
        _, v_star = rhs_funcs(species, [p["deposited_refit"]])
        sim = {"deposited": [], "alternative": []}
        hor = {"deposited": [], "alternative": []}
        for x0 in X0:
            sim["deposited"].append(integrate(f_dep, x0, t_win))
            sim["alternative"].append(integrate(f_alt, x0, t_win))
            hor["deposited"].append(integrate(f_dep, x0, t_hor))
            hor["alternative"].append(integrate(f_alt, x0, t_hor))
        sd, sa = np.array(sim["deposited"]), np.array(sim["alternative"])
        hd, ha = np.array(hor["deposited"]), np.array(hor["alternative"])
        check = float(np.max(np.abs(sd[:, 1:, :] - X) / np.maximum(np.abs(X), 1e-12)))

        rows = X.reshape(-1, 3)
        y = Y[..., species.index(VAR)].reshape(-1)
        f_true = v_dep(rows)[species.index(VAR)]
        f_star = v_star(rows)[0]
        f_a = v_alt(rows)[species.index(VAR)]
        var_y = float(p["target_variance"])

        def L(fv):
            return float(np.mean((fv - y) ** 2) / var_y)

        def rms_by_time(r):
            return np.sqrt(np.mean(r.reshape(X.shape[0], X.shape[1]) ** 2, axis=0)).tolist()
        iN = species.index(VAR)
        err, dev = y - f_true, f_a - f_true
        slope = float(np.dot(err, dev) / np.dot(err, err))
        out["samples"][s] = {
            "estimator_error_vs_returned_deviation": {
                "pearson_r": float(np.corrcoef(err, dev)[0, 1]),
                "slope_dev_on_err": slope,
                "rel_rms_unexplained": float(np.linalg.norm(dev - slope * err)
                                             / np.linalg.norm(dev)),
                "sample_rows": {"err": err[::10].round(12).tolist(),
                                "dev": dev[::10].round(12).tolist()}},
            "pair_class": p["class"], "returned_expr": alt, "returned_skeleton": p["returned"]["skeleton"],
            "deposited_refit": p["deposited_refit"], "L_star": p["L_star"], "L_dep": p["L_dep"],
            "L_returned": p["selected"]["L"], "tau_L": p["tau_L"],
            "check_sim_vs_stored_X_max_rel": check,
            "loss_recomputed": {"deposited_exact": L(f_true), "deposited_refit": L(f_star),
                                "returned": L(f_a)},
            "target_error_rel_rms": float(np.linalg.norm(y - f_true) / np.linalg.norm(f_true)),
            "returned_vs_exact_rel_rms": float(np.linalg.norm(f_a - f_true) / np.linalg.norm(f_true)),
            "rms_by_time": {"target_error": rms_by_time(y - f_true),
                            "returned_minus_target": rms_by_time(f_a - y),
                            "refit_minus_target": rms_by_time(f_star - y),
                            "returned_minus_exact": rms_by_time(f_a - f_true)},
            "X": X.round(7).tolist(),
            "dNdt_target": Y[..., iN].round(9).tolist(),
            "sim_window": {"deposited": sd.round(7).tolist(), "alternative": sa.round(7).tolist()},
            "sim_window_max_abs_diff_N": float(np.max(np.abs(sa[..., iN] - sd[..., iN]))),
            "sim_window_max_rel_diff_N": float(np.max(np.abs(sa[..., iN] - sd[..., iN])
                                                      / np.abs(sd[..., iN]))),
            "sim_horizon": {"deposited": hd.round(7).tolist(), "alternative": ha.round(7).tolist()},
            "sim_horizon_max_abs_diff": [float(np.max(np.abs(ha[..., k] - hd[..., k])))
                                         for k in range(3)],
            "sim_horizon_max_rel_diff_N": float(np.max(np.abs(ha[..., iN] - hd[..., iN])
                                                       / np.abs(hd[..., iN]))),
        }
        print(s, p["class"], "sim check", f"{check:.2e}", "losses",
              {k: f"{v:.3e}" for k, v in out['samples'][s]['loss_recomputed'].items()},
              "e", f"{out['samples'][s]['target_error_rel_rms']:.2e}",
              "alt-vs-exact", f"{out['samples'][s]['returned_vs_exact_rel_rms']:.2e}",
              "win maxrel N", f"{out['samples'][s]['sim_window_max_rel_diff_N']:.2e}",
              "hor maxabs", [f"{v:.2e}" for v in out['samples'][s]['sim_horizon_max_abs_diff']],
              "hor maxrel N", f"{out['samples'][s]['sim_horizon_max_rel_diff_N']:.2e}", flush=True)
    OUT.write_text(json.dumps(out))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
