"""Shared definitions of the clot study: data, derivative estimates, the published model, polynomial
right-hand sides, integration, R-squared, refits, and the classes of term structures.

Imported by the scripts in this directory (numpy, scipy and sympy only; run_pysr.py alone imports
PySR).

Notation. y is the TEG amplitude (mm), v = dy/dt its rate (mm/min), u the CAT thrombin curve (nM),
t in minutes. Every model has the form y' = v, v' = f(y, v, u(t)), integrated from the first
sample t0 = 2/3 min with y(t0) = 0.25 mm (the first measured amplitude of every donor) and
v(t0) = 0. A candidate's f is a polynomial sum_k c_k y^a_k v^b_k u^d_k; its term structure is the
set of exponent triples (a_k, b_k, d_k).
"""

from __future__ import annotations

import bisect
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
CLOT = ROOT / "hypotheses" / "clot"
DATA = CLOT / "data"
SOURCE = DATA / "source"

N_DONORS = 10
Y0 = 0.25           # mm, first sample of every donor's TEG record
MARGIN = 0.05       # adequate on a donor: R-squared >= published R-squared on that donor - MARGIN
STRICT_MARGIN = 0.01  # reported alongside MARGIN
MAJORITY = 6        # a structure holds across donors when it is adequate on at least 6 of 10
VARS = ("y", "v", "u")

# Integration: LSODA (odeint). HMAX keeps the step at or below the 1/3 min sampling interval, so the
# solver cannot step over features of the tabulated thrombin input. Every reported trajectory and
# R-squared uses RTOL and ATOL; inside a refit's optimiser the looser FIT_RTOL and FIT_ATOL apply.
HMAX = 1.0 / 3.0
RTOL = 1e-8
ATOL = 1e-8
FIT_RTOL = 1e-6
FIT_ATOL = 1e-6
MXSTEP = 20000
BLOWUP = 1e4        # |y| or |v| above this freezes the state (a diverging candidate)
FIT_BUDGET = 20.0   # s of wall clock per refit start; the best point evaluated so far is returned


# ------------------------------------------------------------------------------------------ data

def read_grid(name: str) -> list[list[str]]:
    with open(SOURCE / f"{name}.csv", newline="") as f:
        return list(csv.reader(f))


def load_data() -> dict:
    """Dataset7: t (179,), u and y (10, 179) by donor, published k1, k2, k3 (10,) from Fits columns 1-3.

    Fits column 4 equals -1/k3 for every donor (checked here), which fixes the column order."""
    cat, teg = read_grid("CATData"), read_grid("TEGData")
    assert cat[0][0] == "time" and teg[0][0] == "time"
    t = np.array([float(r[0]) for r in cat[1:]])
    assert np.array_equal(t, [float(r[0]) for r in teg[1:]])
    u = np.array([[float(x) for x in r[1:N_DONORS + 1]] for r in cat[1:]]).T
    y = np.array([[float(x) for x in r[1:N_DONORS + 1]] for r in teg[1:]]).T
    fits = np.array([[float(x) for x in r] for r in read_grid("Fits")])
    assert fits.shape[0] == N_DONORS and np.allclose(fits[:, 3], -1 / fits[:, 2], rtol=1e-12, atol=0)
    assert np.all(y[:, 0] == Y0)
    return {"t": t, "u": u, "y": y, "k1": fits[:, 0], "k2": fits[:, 1], "k3": fits[:, 2]}


def rate_and_acceleration(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v = dy/dt and a = dv/dt by second-order central differences (one-sided at the ends)."""
    v = np.gradient(y, t, edge_order=2)
    return v, np.gradient(v, t, edge_order=2)


def r_squared(obs, model) -> float:
    obs, model = np.asarray(obs, float), np.asarray(model, float)
    if model.shape != obs.shape or not np.all(np.isfinite(model)):
        return float("-inf")
    return float(1.0 - np.sum((obs - model) ** 2) / np.sum((obs - obs.mean()) ** 2))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------------------- input

class Input:
    """u(t - delay): linear interpolation of the samples (ts, us); 0 before ts[0]; us[-1] after ts[-1]."""

    def __init__(self, ts, us, delay: float = 0.0):
        self.ts = [float(x) for x in ts]
        self.us = [float(x) for x in us]
        self.delay = float(delay)

    def __call__(self, t: float) -> float:
        s = t - self.delay
        ts, us = self.ts, self.us
        if s < ts[0]:
            return 0.0
        if s >= ts[-1]:
            return us[-1]
        i = bisect.bisect_right(ts, s) - 1
        return us[i] + (s - ts[i]) * (us[i + 1] - us[i]) / (ts[i + 1] - ts[i])

    def sample(self, t: np.ndarray) -> np.ndarray:
        return np.array([self(float(x)) for x in t])


def odeint_quiet(rhs, z0, t, args=(), rtol: float = RTOL, atol: float = ATOL) -> tuple[np.ndarray, bool]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z, info = odeint(rhs, z0, t, args=args, tfirst=True, hmax=HMAX, rtol=rtol, atol=atol,
                         mxstep=MXSTEP, full_output=True)
    return z, info["message"] == "Integration successful."


# ------------------------------------------------------------------------------ published model

def simulate_published(k1: float, k2: float, k3: float, t: np.ndarray, ts: np.ndarray, us: np.ndarray,
                       y0: float = Y0) -> np.ndarray:
    """k3 y'' + y' = k1 u(t - k2), i.e. y' = v, v' = (k1 u(t - k2) - v) / k3, from y(t[0]) = y0, v = 0."""
    inp = Input(ts, us, delay=k2)

    def rhs(tt, z):
        return [z[1], (k1 * inp(tt) - z[1]) / k3]
    z, ok = odeint_quiet(rhs, [y0, 0.0], t)
    return z[:, 0] if ok else np.full(len(t), np.nan)


# ------------------------------------------------------------------------- polynomial structures

def monomial_name(m) -> str:
    parts = [n if e == 1 else f"{n}**{e}" for n, e in zip(VARS, m) if e > 0]
    return "*".join(parts) if parts else "1"


def monomial_order(m) -> tuple:
    """Canonical order: total degree, then terms without u before terms with u, then fewer powers of y."""
    return sum(m), m[2], m[0], tuple(m)


def sort_monomials(monos) -> tuple[tuple[int, int, int], ...]:
    return tuple(sorted({tuple(int(e) for e in m) for m in monos}, key=monomial_order))


def structure_name(monos) -> str:
    return " + ".join(monomial_name(m) for m in sort_monomials(monos))


FAMILIES = ("constant", "rate", "amplitude", "amplitude*rate", "thrombin", "thrombin*state")


def family(m) -> str:
    """Term family of one monomial y^a v^b u^d of v'."""
    a, b, d = m
    if d > 0:
        return "thrombin" if a == b == 0 else "thrombin*state"
    if a == b == 0:
        return "constant"
    if a == 0:
        return "rate"
    if b == 0:
        return "amplitude"
    return "amplitude*rate"


def class_of(monos) -> str:
    present = {family(m) for m in monos}
    return " + ".join(f for f in FAMILIES if f in present)


def is_inert(monos) -> bool:
    """Every term carries a factor v: v = 0 is invariant, so a record starting at rest stays there."""
    return all(m[1] >= 1 for m in monos)


def carries_thrombin(monos) -> bool:
    return any(m[2] >= 1 for m in monos)


class PolyField:
    """v' = sum_k c_k y^a_k v^b_k u(t)^d_k for one structure and one input."""

    def __init__(self, monos, inp: Input):
        e = np.array(sort_monomials(monos), float).reshape(-1, 3)
        self.a, self.b, self.d = e[:, 0], e[:, 1], e[:, 2]
        self.a1, self.b1 = np.maximum(self.a - 1, 0), np.maximum(self.b - 1, 0)
        self.k = len(e)
        self.inp = inp

    def features(self, y, v, u) -> np.ndarray:
        """Monomials evaluated row by row: shape (n, K)."""
        y, v, u = (np.asarray(x, float)[:, None] for x in (y, v, u))
        return y ** self.a * v ** self.b * u ** self.d

    def rhs(self, t, z, c):
        y, v = z[0], z[1]
        if not (abs(y) < BLOWUP and abs(v) < BLOWUP):
            return [0.0, 0.0]
        return [v, float(c @ (y ** self.a * v ** self.b * self.inp(t) ** self.d))]

    def rhs_sens(self, t, z, c):
        """State (y, v) with the forward sensitivities dy/dc_k, dv/dc_k appended."""
        k, y, v = self.k, z[0], z[1]
        out = np.zeros_like(z)
        if not (abs(y) < BLOWUP and abs(v) < BLOWUP):
            return out
        u = self.inp(t)
        ya, vb, ud = y ** self.a, v ** self.b, u ** self.d
        m = ya * vb * ud
        fy = c @ (self.a * y ** self.a1 * vb * ud)
        fv = c @ (self.b * ya * v ** self.b1 * ud)
        out[0], out[1] = v, c @ m
        out[2:2 + k] = z[2 + k:]
        out[2 + k:] = m + fy * z[2:2 + k] + fv * z[2 + k:]
        return out

    def simulate(self, c, t, y0: float = Y0, rtol: float = RTOL, atol: float = ATOL) -> np.ndarray:
        z, ok = odeint_quiet(self.rhs, [y0, 0.0], t, args=(np.asarray(c, float),), rtol=rtol, atol=atol)
        return z[:, 0] if ok else np.full(len(t), np.nan)

    def simulate_sens(self, c, t, y0: float = Y0, rtol: float = RTOL,
                      atol: float = ATOL) -> tuple[np.ndarray, np.ndarray]:
        z0 = np.zeros(2 + 2 * self.k)
        z0[0] = y0
        z, ok = odeint_quiet(self.rhs_sens, z0, t, args=(np.asarray(c, float),), rtol=rtol, atol=atol)
        if not ok:
            return np.full(len(t), np.nan), np.full((len(t), self.k), np.nan)
        return z[:, 0], z[:, 2:2 + self.k]


def derivative_fit(field: PolyField, y, v, u, acc) -> np.ndarray:
    """Linear least squares of the estimated acceleration on the structure's monomials."""
    return np.linalg.lstsq(field.features(y, v, u), acc, rcond=None)[0]


class _OverBudget(Exception):
    pass


def refit(field: PolyField, c0, t, y_obs, max_nfev: int = 200, budget: float = FIT_BUDGET) -> dict:
    """Coefficients minimising the squared difference between the integrated y and y_obs.

    Levenberg-Marquardt (scipy least_squares, method lm) from c0, Jacobian from the forward
    sensitivities, variables scaled by the Jacobian column norms, integration at FIT_RTOL and
    FIT_ATOL. A start that exceeds `budget` seconds stops and returns the best point it evaluated
    (status -1). The returned R-squared is recomputed at RTOL and ATOL."""
    cache: dict = {}
    best = {"sse": np.inf, "c": np.asarray(c0, float), "n": 0}
    start = time.time()

    def solve(c):
        key = np.asarray(c, float).tobytes()
        if key not in cache:
            if time.time() - start > budget:
                raise _OverBudget
            cache.clear()
            cache[key] = field.simulate_sens(c, t, rtol=FIT_RTOL, atol=FIT_ATOL)
        return cache[key]

    def fun(c):
        y, _ = solve(c)
        r = np.where(np.isfinite(y - y_obs), y - y_obs, 1e6)
        best["n"] += 1
        sse = float(r @ r)
        if sse < best["sse"]:
            best.update(sse=sse, c=np.array(c, float))
        return r

    def jac(c):
        _, s = solve(c)
        return np.where(np.isfinite(s), s, 0.0)

    c0 = np.asarray(c0, float)
    try:
        res = least_squares(fun, c0, jac=jac, method="lm", x_scale="jac", ftol=1e-12, xtol=1e-12,
                            gtol=1e-12, max_nfev=max_nfev)
        c, status, nfev = res.x, int(res.status), int(res.nfev)
    except _OverBudget:
        c, status, nfev = best["c"], -1, best["n"]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        c, status, nfev = best["c"], -100, best["n"]
    y = field.simulate(c, t)
    return {"c": [float(x) for x in c], "r2": r_squared(y_obs, y), "status": status, "nfev": nfev}
