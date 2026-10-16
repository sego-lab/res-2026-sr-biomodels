"""Part 1, step 1 (published model): the published model reproduced from the publication's data and
parameters.

    <python> hypotheses/clot/scripts/published_model.py

The publication's plasma model is k3 y'' + y' = k1 u(t - k2): TEG amplitude y driven by the CAT
thrombin curve u through an input delay k2, a first-order lag k3 and an integrator, with k1, k2,
k3 fitted per donor (Fits.csv columns 1-3). For each donor this script

1. integrates the published k1, k2, k3 under two conventions and scores R-squared:
     authors  as the publication's script TEG_Plasma_model_Validation5normal.m evaluates it:
              lsim(tf(k1, [k3 1 0], 'InputDelay', k2), CAT, T) with T = linspace(0, 60, 179), the
              179 CAT samples placed on T, the zero initial state, and the result compared index by
              index with the 179 TEG samples (RSquaredValue.m);
     common   the convention used for every model in this study: y' = v,
              v' = (k1 u(t - k2) - v) / k3 from y = 0.25 mm and v = 0 at the first sample
              (t0 = 2/3 min) on the measured time grid, u interpolated linearly and 0 before t0;
2. re-estimates k1, k2, k3 de novo under each convention by least squares on the trajectory. The
   output is linear in k1 (y = y(t0) + k1 g(t; k2, k3)), so k1 is solved in closed form on a grid
   of k2 (0 to 30 min, step 0.25) by k3 (60 values, 0.5 to 30 min, log-spaced); all three are then
   refined jointly (scipy least_squares, trust region reflective, k2 and k3 bounded below by 0)
   from the best grid point. No published value is used as a start.

Writes hypotheses/clot/data/published_model.json: per donor the published and re-estimated
parameters, their R-squared under both conventions, and the common-convention trajectory of the
published parameters on the measured grid (used by the figure).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

import clot_common as C

K2_GRID = np.arange(0.0, 30.0 + 1e-9, 0.25)
K3_GRID = np.geomspace(0.5, 30.0, 60)
T_AUTHORS = np.linspace(0.0, 60.0, 179)


def setup(d: dict, i: int, convention: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(time grid, CAT sample times, initial amplitude) of one convention."""
    if convention == "authors":
        return T_AUTHORS, T_AUTHORS, 0.0
    return d["t"], d["t"], C.Y0


def simulate(d, i, convention, k1, k2, k3) -> np.ndarray:
    t, ts, y0 = setup(d, i, convention)
    return C.simulate_published(k1, k2, k3, t, ts, d["u"][i], y0=y0)


def estimate(d: dict, i: int, convention: str) -> dict:
    y_obs = d["y"][i]
    t, ts, y0 = setup(d, i, convention)
    best = (np.inf, None)
    for k2 in K2_GRID:
        for k3 in K3_GRID:
            g = C.simulate_published(1.0, k2, k3, t, ts, d["u"][i], y0=0.0)
            k1 = float(np.dot(g, y_obs - y0) / np.dot(g, g))
            sse = float(np.sum((y0 + k1 * g - y_obs) ** 2))
            if sse < best[0]:
                best = (sse, (k1, float(k2), float(k3)))
    grid = best[1]

    def resid(p):
        return C.simulate_published(p[0], p[1], p[2], t, ts, d["u"][i], y0=y0) - y_obs
    res = least_squares(resid, grid, bounds=([-np.inf, 0.0, 1e-3], [np.inf, np.inf, np.inf]),
                        method="trf", x_scale=[0.01, 1.0, 1.0], diff_step=1e-6, ftol=1e-14, xtol=1e-14,
                        gtol=1e-14, max_nfev=2000)
    k1, k2, k3 = (float(x) for x in res.x)
    return {"k1": k1, "k2": k2, "k3": k3, "grid_start": list(grid), "status": int(res.status),
            "r2": C.r_squared(y_obs, simulate(d, i, convention, k1, k2, k3))}


def main() -> int:
    d = C.load_data()
    donors = []
    for i in range(C.N_DONORS):
        pub = {"k1": float(d["k1"][i]), "k2": float(d["k2"][i]), "k3": float(d["k3"][i])}
        r2 = {cv: C.r_squared(d["y"][i], simulate(d, i, cv, *pub.values())) for cv in ("authors", "common")}
        est = {cv: estimate(d, i, cv) for cv in ("authors", "common")}
        donors.append({
            "donor": i + 1, "published": pub, "r2_published": r2, "reestimated": est,
            "max_amplitude": float(d["y"][i].max()), "peak_thrombin": float(d["u"][i].max()),
            "t_peak_thrombin": float(d["t"][int(np.argmax(d["u"][i]))]),
            "y_published_common": [round(float(x), 6) for x in simulate(d, i, "common", *pub.values())],
        })
        e = est["common"]
        print(f"donor {i + 1:2d}  R2 published authors {r2['authors']:.6f} common {r2['common']:.6f}  "
              f"re-estimated (common) k1 {e['k1']:.6f} k2 {e['k2']:.4f} k3 {e['k3']:.4f} R2 {e['r2']:.6f}  "
              f"(published {pub['k1']:.6f} {pub['k2']:.4f} {pub['k3']:.4f})")
    C.write_json(C.DATA / "published_model.json", {
        "model": "k3 y'' + y' = k1 u(t - k2); y' = v, v' = (k1 u(t - k2) - v) / k3",
        "conventions": {
            "authors": "lsim of tf(k1, [k3 1 0], InputDelay k2) on T = linspace(0, 60, 179), CAT samples on T, "
                       "zero initial state, compared index by index with the TEG samples",
            "common": "y(t0) = 0.25, v(t0) = 0 at t0 = 2/3 min on the measured grid; u linear between samples, 0 before t0",
        },
        "integration": {"method": "LSODA (scipy odeint)", "hmax": C.HMAX, "rtol": C.RTOL, "atol": C.ATOL},
        "reestimation": {"k2_grid": [float(K2_GRID[0]), float(K2_GRID[-1]), 0.25],
                         "k3_grid": [float(K3_GRID[0]), float(K3_GRID[-1]), len(K3_GRID)],
                         "refinement": "scipy least_squares trf, k2 >= 0, k3 >= 1e-3"},
        "t": [float(x) for x in d["t"]],
        "donors": donors,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
