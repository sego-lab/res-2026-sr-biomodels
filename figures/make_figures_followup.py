"""Regenerate the three figures of the follow-up analysis (unrecovered equations, case
BIOMD0000001023 normal cells N) as standalone SVG files.

    python figures/make_figures_followup.py [--root ROOT] [--out OUT]

ROOT defaults to the archive root (parent of figures/); OUT defaults to figures/out/.
Inputs, relative to ROOT:
    hypotheses/cancer/data/case_1023.json    stored states, simulations, estimator-error rows
    hypotheses/cancer/data/unrecovered.json  refitted coefficients of the returned equations, V5lex class
    hypotheses/cancer/data/literature.json   coefficients of alternative A3 (key "A3")
Outputs:
    fig10_case1023_states.svg            states of sample s80008, deposited and A1 simulations
    fig11_case1023_estimator_error.svg   returned-model deviation against estimator error
    fig12_case1023_percapita_rates.svg   per-capita rate functions of N

The drawing code is the code that drew the inline figures of the follow-up report, with
unchanged geometry and classes. For standalone use,
CSS variables are resolved to the light-theme colours of the report stylesheet, the used CSS
classes are embedded in a <style> block, HTML named entities are written as characters, a
background rectangle and an 8-unit margin are added, and the legend that the report placed
in HTML above the figure is drawn in SVG below the plot. Requires numpy.
"""
import argparse
import html
import html.entities
import json
import math
import re
from pathlib import Path

import numpy as np

E = html.escape
SPEC = ["Normal_cells", "Tumor_cells", "Immune_cells"]
SYM = {"Normal_cells": "N", "Tumor_cells": "T", "Immune_cells": "I"}

# Light-theme values of the report stylesheet (hypotheses/cancer/scripts/style.css, :root).
COLOURS = {
    "surface": "#fbfbfa", "ink": "#111414", "ink-2": "#4c524f", "muted": "#7c837f",
    "accent": "#0f5f6b", "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100",
    "chart-grid": "#e1e4e0", "chart-axis": "#c4ccc6",
}
STYLE = (
    'text{font-family:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif}'
    ".ink{fill:#111414} .ink2{fill:#4c524f} .mut{fill:#7c837f}"
    ".gl{stroke:#e1e4e0;stroke-width:1} .axl{stroke:#c4ccc6;stroke-width:1}"
    ".ref{stroke:#4c524f;stroke-width:1.2;stroke-dasharray:4 3}"
    ".st1{stroke:#2a78d6} .st2{stroke:#eb6834} .st3{stroke:#1baf7a} .st4{stroke:#eda100}"
    ".ln{fill:none;stroke-width:2}"
)
PAD = 8


# ------------------------------------------------------------------ data
def load(root: Path):
    """Read the three data files and set the derived quantities used by the figure functions."""
    global U, C, LIT, PAIRS, CASE, S, A1, a1, K1, A1r, A1g, A1e, A2, A2p, A3, DEP, DEPb, NLO, NHI
    here = root / "hypotheses" / "cancer"
    U = json.loads((here / "data/unrecovered.json").read_text())
    C = json.loads((here / "data/case_1023.json").read_text())
    LIT = json.loads((here / "data/literature.json").read_text())
    PAIRS = U["pairs"]
    CASE = {p["pool"]: p for p in PAIRS if p["model_id"] == "BIOMD0000001023"}
    S = C["samples"]
    A1 = CASE["s80008"]["selected"]["terms"]
    a1 = coeffs(A1)
    K1 = a1[("denominator", "1")]
    A1r, A1g, A1e = (a1[("numerator", "Normal_cells")] / K1, -a1[("numerator", "Normal_cells*Tumor_cells")] / K1,
                     -a1[("numerator", "Immune_cells*Normal_cells")] / K1)
    A2 = {s: coeffs(CASE[s]["selected"]["terms"]) for s in ("s80007", "s80009")}
    A2p = {s: {"r": c[("numerator", "Normal_cells")], "b": -c[("numerator", "Normal_cells**2")],
               "g": -c[("numerator", "Normal_cells*Tumor_cells")], "c": c[("numerator", "Normal_cells**2*Tumor_cells")],
               "e": -c[("numerator", "Immune_cells*Normal_cells")]} for s, c in A2.items()}
    for s, v in A2p.items():
        v["KT"], v["Kcap"] = v["g"] / v["c"], v["r"] / v["b"]
    A3 = LIT["A3"]
    # Deposited parameters of BIOMD0000001023 (normal-cell equation).
    DEP = {"r": 0.4312, "beta1": 2.99e-6, "eta": 0.1379, "gamma": 0.9314}
    DEPb = 1.289288e-6
    Nall = np.concatenate([np.array(S[s]["X"])[..., 0].ravel() for s in S])
    NLO, NHI = float(Nall.min()), float(Nall.max())


def coeffs(expr_terms):
    return {(t["part"], t["monomial"]): t["coefficient"] for t in expr_terms}


# ------------------------------------------------------------------ drawing helpers
def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{E(label)}" '
            f'style="width:100%;height:auto;max-width:{w}px">{body}</svg>')


def T(x, y, s, cls="ink2", size=11, anchor="start", weight=None, extra=""):
    wt = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}"{wt} {extra}>{s}</text>'


def tip(s):
    return f"<title>{E(s)}</title>"


def pts(xs, ys):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


class Panel:
    def __init__(self, ox, oy, w, h, xlo, xhi, ylo, yhi, logx=False, ml=50, mb=34, mt=22, mr=12):
        self.ox, self.oy, self.w, self.h = ox, oy, w, h
        self.xlo, self.xhi, self.ylo, self.yhi, self.logx = xlo, xhi, ylo, yhi, logx
        self.ml, self.mb, self.mt, self.mr = ml, mb, mt, mr

    def X(self, x):
        a, b, v = self.xlo, self.xhi, x
        if self.logx:
            a, b, v = math.log10(a), math.log10(b), math.log10(max(x, 1e-300))
        return self.ox + self.ml + (self.w - self.ml - self.mr) * (v - a) / (b - a)

    def Y(self, y):
        y = min(max(y, self.ylo), self.yhi)
        return self.oy + self.h - self.mb - (self.h - self.mb - self.mt) * (y - self.ylo) / (self.yhi - self.ylo)

    def frame(self, title, xt, yt, xlab, ylab, yfmt=None, xfmt=None):
        b = [T(self.ox + self.ml, self.oy + 13, title, "ink", 12, weight=600)]
        x0, x1 = self.X(self.xlo), self.X(self.xhi)
        for t in yt:
            b.append(f'<line x1="{x0:.1f}" y1="{self.Y(t):.1f}" x2="{x1:.1f}" y2="{self.Y(t):.1f}" class="gl"/>')
            b.append(T(x0 - 6, self.Y(t) + 3.5, (yfmt or (lambda v: f"{v:g}"))(t).replace("-", "&minus;"), "mut", 10, "end"))
        yb = self.Y(self.ylo)
        b.append(f'<line x1="{x0:.1f}" y1="{yb:.1f}" x2="{x1:.1f}" y2="{yb:.1f}" class="axl"/>')
        for t in xt:
            b.append(f'<line x1="{self.X(t):.1f}" y1="{yb:.1f}" x2="{self.X(t):.1f}" y2="{yb + 4:.1f}" class="axl"/>')
            b.append(T(self.X(t), yb + 15, (xfmt or (lambda v: f"{v:g}"))(t), "mut", 10, "middle"))
        b.append(T((x0 + x1) / 2, self.oy + self.h - 4, xlab, "mut", 10.5, "middle"))
        ym = (self.Y(self.ylo) + self.Y(self.yhi)) / 2
        b.append(T(self.ox + 11, ym, ylab, "mut", 10.5, "middle", extra=f'transform="rotate(-90 {self.ox + 11:.1f} {ym:.1f})"'))
        return "".join(b)


def pow10(v):
    e = int(round(math.log10(v)))
    return {0: "1", 1: "10"}.get(e, "10" + str(e).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")))


# ------------------------------------------------------------------ figure 10: data and simulations
def fig_traj():
    s = "s80008"
    d = S[s]
    X = np.array(d["X"])
    tw = np.array(C["t_window"])
    sd = np.array(d["sim_window"]["deposited"])
    sa = np.array(d["sim_window"]["alternative"])
    W, pw, ph = 1000, 495, 250
    rng = {"Normal_cells": (0, 1.4, [0, 0.35, 0.7, 1.05, 1.4]), "Tumor_cells": (0.6, 2.8, [0.6, 1.15, 1.7, 2.25, 2.8]),
           "Immune_cells": (0.6, 1.6, [0.6, 0.85, 1.1, 1.35, 1.6])}
    body = []
    for k, sp in enumerate(SPEC):
        ox, oy = (k % 2) * (pw + 10), (k // 2) * (ph + 8)
        lo, hi, yt = rng[sp]
        P = Panel(ox, oy, pw, ph, 0, 1.875, lo, hi)
        body.append(P.frame(f"{sp.replace('_', ' ')} ({SYM[sp]})", [0, 0.5, 1, 1.5, 1.875], yt, "time (days)",
                            "relative concentration", xfmt=lambda v: f"{v:g}"))
        for r in range(X.shape[0]):
            body.append(f'<polyline class="ln st1" stroke-width="1" opacity="0.5" points="{pts(map(P.X, tw), map(P.Y, sd[r, :, k]))}"/>')
        for r in range(X.shape[0]):
            body.append(f'<polyline class="ln st2" stroke-width="1.1" stroke-dasharray="4 4" opacity="0.8" points="{pts(map(P.X, tw), map(P.Y, sa[r, :, k]))}"/>')
        dots = []
        for r in range(X.shape[0]):
            for j in range(4, X.shape[1], 5):
                dots.append(f'<circle cx="{P.X(tw[j + 1]):.1f}" cy="{P.Y(X[r, j, k]):.1f}" r="1.7"/>')
        body.append(f'<g fill="var(--ink-2)" opacity="0.55">{"".join(dots)}'
                    f'{tip(f"{sp}: stored data, 40 replicates, every 5th of 100 retained times")}</g>')
    # difference panel
    ox, oy = pw + 10, ph + 8
    P = Panel(ox, oy, pw, ph, 0, 1.875, -4e-5, 1e-4, ml=58)
    disc = float(np.max(np.abs(sd[:, 1:, 0] - X[..., 0])))
    body.append(P.frame("N: returned minus deposited simulation", [0, 0.5, 1, 1.5, 1.875],
                        [-4e-5, -2e-5, 0, 2e-5, 4e-5, 6e-5, 8e-5, 1e-4], "time (days)", "N_A1 − N_deposited (×10⁻⁵)",
                        yfmt=lambda v: f"{v * 1e5:.0f}"))
    body.append(f'<rect x="{P.X(0):.1f}" y="{P.Y(disc):.1f}" width="{P.X(1.875) - P.X(0):.1f}" height="{P.Y(-disc) - P.Y(disc):.1f}" '
                f'fill="var(--accent)" opacity="0.16">{tip(f"band: max |stored N - tight re-integration| = {disc:.2e} (integration error carried by the data)")}</rect>')
    body.append(T(P.X(1.86), P.Y(-disc) + 12, f"&plusmn;{disc:.1e}: integration error in stored N", "mut", 9.5, "end"))
    for r in range(X.shape[0]):
        body.append(f'<polyline class="ln st2" stroke-width="1" opacity="0.6" points="{pts(map(P.X, tw), map(P.Y, sa[r, :, 0] - sd[r, :, 0]))}"/>')
    mx = float(np.max(np.abs(sa[..., 0] - sd[..., 0])))
    body.append(T(P.X(0.05), P.Y(9.2e-5), f"max |difference| {mx:.1e} of N up to {X[..., 0].max():.2f}", "ink2", 10))
    leg = [("dot", "ink-2", None, "stored data (sample s80008)"),
           ("line", "s1", None, "deposited model, simulated"),
           ("line", "s2", "4 4", "A1 (returned for s80008) in place of the N equation, simulated")]
    return (W, 2 * ph + 8, "".join(body),
            "Trajectories of the 40 replicates of sample s80008 with deposited and returned-model simulations", leg)


# ------------------------------------------------------------------ figure 11: estimator error vs returned deviation
def fig_err():
    W, pw, ph = 1000, 326, 300
    body = []
    for k, s in enumerate(("s80007", "s80008", "s80009")):
        e = S[s]["estimator_error_vs_returned_deviation"]
        x, y = np.array(e["sample_rows"]["err"]), np.array(e["sample_rows"]["dev"])
        P = Panel(k * (pw + 11), 0, pw, ph, -1e-4, 3e-4, -1e-4, 3e-4, ml=46)
        ticks = [-1e-4, 0, 1e-4, 2e-4, 3e-4]
        f = lambda v: f"{v * 1e4:.0f}"
        lab = "A1" if s == "s80008" else "A2"
        body.append(P.frame(f"{s} &middot; {lab} &middot; class {CASE[s]['class']}", ticks, ticks,
                            "target − exact dN/dt (×10⁻⁴ per day)", "returned − exact dN/dt (×10⁻⁴ per day)", yfmt=f, xfmt=f))
        body.append(f'<line x1="{P.X(-1e-4):.1f}" y1="{P.Y(-1e-4):.1f}" x2="{P.X(3e-4):.1f}" y2="{P.Y(3e-4):.1f}" class="ref"/>')
        col = "var(--s2)" if s == "s80008" else "var(--s3)"
        body.append(f'<g fill="{col}" opacity="0.6">' + "".join(
            f'<circle cx="{P.X(a):.1f}" cy="{P.Y(b):.1f}" r="2"/>' for a, b in zip(x, y)) + tip(f"{s}: 400 of 4000 rows (every 10th)") + "</g>")
        body.append(T(P.X(-0.9e-4), P.Y(2.75e-4), f"Pearson r = {e['pearson_r']:.3f}", "ink", 10.5))
        body.append(T(P.X(-0.9e-4), P.Y(2.45e-4), f"slope = {e['slope_dev_on_err']:.3f}", "ink2", 10.5))
        body.append(T(P.X(2.5e-4) + 6, P.Y(2.5e-4) + 14, "y = x", "mut", 9.5, "start"))
    return W, ph, "".join(body), "Returned model deviation from the exact right-hand side against the estimator error", []


# ------------------------------------------------------------------ figure 12: per-capita functions of N
def fig_rates():
    W, pw, ph = 1000, 495, 300
    Ng = np.logspace(-2, 6, 400)
    a = A2p["s80007"]
    body = []

    def line(P, ys, cls, dash="", w=2, label=""):
        ok = np.isfinite(ys)
        s = f'<polyline class="ln {cls}" stroke-width="{w}" {dash} points="{pts(map(P.X, Ng[ok]), map(P.Y, ys[ok]))}">{tip(label)}</polyline>'
        return s

    xt = [1e-2, 1, 1e2, 1e4, 1e6]
    # (a) proliferation
    P = Panel(0, 0, pw, ph, 1e-2, 1e6, -0.5, 0.5, logx=True)
    body.append(f'<rect x="{P.X(NLO):.1f}" y="{P.Y(0.5):.1f}" width="{P.X(NHI) - P.X(NLO):.1f}" height="{P.Y(-0.5) - P.Y(0.5):.1f}" fill="var(--accent)" opacity="0.13">{tip(f"observed N range {NLO:.3f} to {NHI:.3f}")}</rect>')
    body.append(P.frame("(a) per-capita proliferation of N, with T = I = 0", xt, [-0.5, -0.25, 0, 0.25, 0.5],
                        "normal-cell density N (model units, N(0) = 1)", "per day", xfmt=pow10))
    body.append(line(P, DEP["r"] * (1 - DEP["beta1"] * Ng), "st1", label="deposited r(1 - beta1 N)"))
    body.append(line(P, A1r / (1 + Ng / K1), "st2", 'stroke-dasharray="6 4"', label=f"A1 r/(1 + N/K), K = {K1:.0f}"))
    body.append(line(P, a["r"] - a["b"] * Ng, "st3", 'stroke-dasharray="2 3"', w=2.4, label="A2 (s80007) r - b N"))
    body.append(line(P, (A3["r"] - A3["c"] * Ng) / (1 + Ng / A3["K"]), "st4", 'stroke-dasharray="9 3 2 3"', label=f"A3 (s80007 front) (r - cN)/(1 + N/K), K = {A3['K']:.0f}"))
    body.append(T(P.X(3e4), P.Y(0.46), "deposited", "ink2", 10, "middle"))
    body.append(T(P.X(2500), P.Y(-0.25), "A3", "ink2", 10, "start"))
    body.append(T(P.X(1.5e4), P.Y(0.06), "A1", "ink2", 10, "start"))
    body.append(T(P.X(560), P.Y(-0.42), "A2", "ink2", 10, "end"))
    body.append(T(P.X(math.sqrt(NLO * NHI)), P.Y(-0.47), "observed", "mut", 9.5, "middle"))
    # (b) tumor-induced loss per unit T
    P = Panel(pw + 10, 0, pw, ph, 1e-2, 1e6, -0.5, 1.0, logx=True)
    body.append(f'<rect x="{P.X(NLO):.1f}" y="{P.Y(1.0):.1f}" width="{P.X(NHI) - P.X(NLO):.1f}" height="{P.Y(-0.5) - P.Y(1.0):.1f}" fill="var(--accent)" opacity="0.13"/>')
    body.append(P.frame("(b) tumor-induced loss rate of N per normal cell per unit T", xt, [-0.5, 0, 0.5, 1.0],
                        "normal-cell density N (model units, N(0) = 1)", "per day per unit T", xfmt=pow10))
    body.append(line(P, np.full_like(Ng, DEP["gamma"]), "st1", label="deposited gamma (mass action)"))
    body.append(line(P, A1g / (1 + Ng / K1), "st2", 'stroke-dasharray="6 4"', label=f"A1 gamma/(1 + N/K), K = {K1:.0f}"))
    body.append(line(P, a["g"] - a["c"] * Ng, "st3", 'stroke-dasharray="2 3"', w=2.4, label=f"A2 (s80007) gamma(1 - N/K_T), K_T = {a['KT']:.0f}"))
    body.append(line(P, A3["g"] / (1 + Ng / A3["K"]), "st4", 'stroke-dasharray="9 3 2 3"', label=f"A3 (s80007 front) gamma/(1 + N/K), K = {A3['K']:.0f}"))
    body.append(T(P.X(3e4), P.Y(0.97) - 4, "deposited", "ink2", 10, "middle"))
    body.append(T(P.X(300), P.Y(0.62), "A3", "ink2", 10, "end"))
    body.append(T(P.X(1.4e4), P.Y(0.16), "A1", "ink2", 10, "start"))
    body.append(T(P.X(1000) - 4, P.Y(-0.2), "A2", "ink2", 10, "end"))
    for kv, lab in ((K1, "K"), (a["KT"], "K_T")):
        body.append(f'<line x1="{P.X(kv):.1f}" y1="{P.Y(1.0):.1f}" x2="{P.X(kv):.1f}" y2="{P.Y(-0.5):.1f}" stroke="var(--muted)" stroke-dasharray="1 3"/>')
    body.append(T(P.X(K1) + 3, P.Y(-0.42), f"K = {K1:.0f}", "mut", 9.5))
    body.append(T(P.X(a["KT"]) - 3, P.Y(-0.42), f"K_T = {a['KT']:.0f}", "mut", 9.5, "end"))
    leg = [("line", "s1", None, "deposited"),
           ("line", "s2", "6 4", f"A1 (s80008), K = {K1:.0f}"),
           ("line", "s3", "2 3", "A2 (s80007; s80009 within 1 per cent)"),
           ("line", "s4", "9 3 2 3", f"A3 (s80007 front, not returned), K = {A3['K']:.0f}"),
           ("band", "accent", None, f"observed N range {NLO:.3f} to {NHI:.3f}")]
    return W, ph, "".join(body), "Per-capita rate functions of normal-cell density", leg


# ------------------------------------------------------------------ standalone output
def legend(items, w, y0):
    """Legend rows below the plot; item widths from an estimated 0.56 em per character at 12 px."""
    out, x, y, rows = [], 0.0, y0 + 14, 1
    for kind, col, dash, text in items:
        iw = 26 + 0.56 * 12 * len(text) + 18
        if x > 0 and x + iw > w:
            x, y, rows = 0.0, y + 18, rows + 1
        c = f"var(--{col})"
        if kind == "dot":
            out.append(f'<circle cx="{x + 9:.1f}" cy="{y - 4:.1f}" r="3.5" fill="{c}"/>')
        elif kind == "band":
            out.append(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="18" height="11" rx="3" fill="{c}" opacity="0.3"/>')
        else:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<line x1="{x:.1f}" y1="{y - 4:.1f}" x2="{x + 18:.1f}" y2="{y - 4:.1f}" stroke="{c}" stroke-width="2"{da}/>')
        out.append(f'<text x="{x + 24:.1f}" y="{y:.1f}" class="ink2" font-size="12">{E(text)}</text>')
        x += iw
    return '<g class="legend">' + "".join(out) + "</g>", (6 + 18 * rows if items else 0)


def xml_text(s):
    """Resolve CSS variables to colours and HTML named entities to characters (XML-safe output)."""
    s = re.sub(r"var\(--([a-z0-9-]+)\)", lambda m: COLOURS[m.group(1)], s)
    keep = {"amp", "lt", "gt", "quot", "apos"}
    return re.sub(r"&([A-Za-z][A-Za-z0-9]*);",
                  lambda m: m.group(0) if m.group(1) in keep else chr(html.entities.name2codepoint[m.group(1)]), s)


def standalone(w, h, body, label, leg, title):
    lg, lh = legend(leg, w, h)
    H = h + lh
    vb = f"{-PAD} {-PAD} {w + 2 * PAD} {H + 2 * PAD}"
    s = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
         f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{w + 2 * PAD}" height="{H + 2 * PAD}" '
         f'role="img" aria-label="{E(label)}">'
         f"<title>{E(title)}</title><style>{STYLE}</style>"
         f'<rect class="bg" x="{-PAD}" y="{-PAD}" width="{w + 2 * PAD}" height="{H + 2 * PAD}" fill="var(--surface)"/>'
         f'<g class="plot">{body}</g>{lg}</svg>\n')
    return xml_text(s)


FIGURES = [
    ("fig10_case1023_states.svg", fig_traj,
     "Sample s80008: stored states, deposited model and alternative A1 simulated from the same 40 initial conditions"),
    ("fig11_case1023_estimator_error.svg", fig_err,
     "Returned model minus exact right-hand side against central-difference target error, row by row"),
    ("fig12_case1023_percapita_rates.svg", fig_rates,
     "Per-capita rates of the normal-cell equation of BIOMD0000001023 as functions of N"),
]


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=here.parent, help="archive root holding hypotheses/cancer/data/")
    ap.add_argument("--out", type=Path, default=here / "out", help="output directory")
    a = ap.parse_args()
    load(a.root.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn, title in FIGURES:
        w, h, body, label, leg = fn()
        (a.out / name).write_text(standalone(w, h, body, label, leg, title), encoding="utf-8")
        print("wrote", a.out / name)


if __name__ == "__main__":
    main()
