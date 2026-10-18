"""Regenerate the nine figures of the main study report as standalone SVG files.

Figures 1, 3 and 5 to 9 plot the full-window study (runs/perturb-e/: candidate controls at
M = 101 and M = 201 on [0, stop], the adopted control fd8-m201, its six perturbation axes and the
classes of the lost pairs); figure 1 also shows the earlier reference points. Figures 2 and 4 plot
the full-window screen and the weak-form pilot (runs/perturb-d/), which have no counterpart in
runs/perturb-e/.

The numbers are read directly from the stored run files under --root (no fit, score, threshold or
class is computed here). The drawing code is a port of the report builder; geometry and style are
unchanged, colours are resolved to the light-theme values of the report style sheet, and each file
carries its own <style> block and a background rectangle so that it renders without the report.

Usage:
  python figures/make_figures_main.py [--root ROOT] [--out DIR]

ROOT defaults to the archive root (the parent of figures/). DIR defaults to ROOT/figures/out.
Dependencies: Python 3.10 or later, standard library only.
"""
import argparse
import html
import json
import math
import re
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = None
READ = {}  # figure key -> list of files read (relative paths as resolved)


def J(rel, fig):
    for f in fig:
        READ.setdefault(f, [])
        if rel not in READ[f]:
            READ[f].append(rel)
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(f"required data file missing under root: {rel}")
    return json.loads(p.read_text())


# ----------------------------------------------------------------------------- data (figure inputs)
AX = ["n", "p", "m", "noise", "window", "estimator"]
CONTROL_ID = "fd8-m201"   # adopted control of the full-window study (runs/perturb-e/control/adopted.json)
CANDS = ["fd2-t2", "fd8-t2", "fd6-t2", "fd8-m201", "fd6-m201"]
SAMPLES = ("s80007", "s80008", "s80009")


def sum_pools(d, key="with"):
    out = {"overall": 0, "mass_action": 0, "saturating": 0}
    for v in d["counts_per_pool"].values():
        for k in out:
            out[k] += v[key][k]
    return out


def collect():
    D = {}
    # predecessor reference points (figure 1)
    pb = J("runs/perturb-b/control/gp_ls0.05_no_t0/score/rule-relative-k1/pooled_score.json", ["fig01"])
    ca = J("runs/g4/prod2-score/pooled_score.json", ["fig01"])
    of114 = {"overall": 114, "mass_action": 66, "saturating": 48}
    D["pb"] = {"with": sum_pools(pb), "of": of114}
    D["ca"] = {"with": sum_pools(ca), "of": of114}
    assert D["pb"]["with"]["overall"] == 62 and D["ca"]["with"]["overall"] == 105

    # V5lex and earlier-rule pooled counts of the 1601-time reference and the screen fits (figures 1, 2)
    v5 = J("runs/perturb-d/v5lex/summary.json", ["fig01", "fig02"])
    v5rows = {r["config_id"]: r for r in v5["rows"]}
    D["v5_reference"] = {"v5": v5rows["control"]["v5lex"]["pooled"], "er": v5rows["control"]["earlier_rule"]["stored"]["pooled"]}

    # full-window screen (figure 2)
    scr = J("runs/perturb-d/screen/summary.json", ["fig02"])
    screen = []
    for r in scr["rows"]:
        c = r["config_id"]
        vr = v5rows[c]
        er = vr["earlier_rule"]["stored"]["pooled"]
        assert er["mass_action"] == r["own"]["sum_j"]["mass_action"] and er["saturating"] == r["own"]["sum_j"]["saturating"], c
        screen.append({"config": c, "M": r["M"], "N": r["N"], "d": r["d"], "P": r["P"], "rows": r["rows_per_equation"],
                   "own": r["own"]["sum_j"], "v5": vr["v5lex"]["pooled"], "median_e": r["target_error"]["median_e"]})
    D["screen"] = screen

    # candidate controls of the full-window study, V5lex (figures 1, 5)
    sm = J("runs/perturb-e/control/summary.json", ["fig01", "fig05"])
    cands = {r["config_id"]: {"config": r["config_id"], "M": r["M"], "N": r["N"], "p": r["p"],
                              "per_sample": r["v5lex"]["per_sample"], "pooled": r["v5lex"]["pooled"]} for r in sm["rows"]}
    assert sorted(cands) == sorted(CANDS)
    D["cands"] = cands

    # stage (a) target-error pilots of the candidate estimators, M = 101 and M = 201 (figure 3)
    D["pilot"] = {}
    for key, rel in (("m101", "runs/perturb-e/control/pilot-r1.json"), ("m201", "runs/perturb-e/control/m201/pilot.json")):
        p = J(rel, ["fig03"])
        D["pilot"][key] = {"carried": p["carried"],
                           "variants": {v: {c: p["variants"][v]["stats"][c]["median_e"] for c in ("mass_action", "saturating")}
                                        for v in ("fd2", "fd4", "fd6", "fd8", "ref1601")}}

    # weak-form no-fit pilot under the two derivative-weight normalizations (figure 4)
    wp1 = J("runs/perturb-d/weak/pilot-r1.json", ["fig04"])
    wp0 = J("runs/perturb-d/weak/pilot.json", ["fig04"])
    D["weak_pilot"] = {m: {"first_moment": wp1["selection"][m]["median_e_w_over_e_control_saturating"],
                         "sum_phi": wp0["selection"][m]["median_e_w_over_e_control_saturating"]} for m in ("m51", "m101")}

    # perturbation axes relative to the control fd8-m201 (figures 6, 7, 8)
    axes = {}
    for a in AX:
        s = J(f"runs/perturb-e/axes/{a}/summary.json", ["fig06", "fig07"] + (["fig08"] if a in ("n", "p", "window") else []))
        levels = []
        for nm in s["decision"]["order_mildest_to_most_severe"]:
            L = s["levels"][nm]
            levels.append({"name": nm, "value": L["value"], "pooled": L["pooled"], "loss": L["loss"],
                           "median_e": L["target_error_structure"]["overall"]["median_e"]})
        axes[a] = {"reported": s["reported_level"], "comparison": s["comparison_level"], "levels": levels,
                   "control": s["control"]}
        assert s["control"]["config_id"] == CONTROL_ID
    D["axes"] = axes
    D["control_count"] = axes["n"]["control"]["pooled"]["overall"]
    D["control_median_e"] = axes["n"]["control"]["target_error_structure"]["overall"]["median_e"]
    assert D["control_count"] == cands[CONTROL_ID]["pooled"]["overall"]

    # control replicates (figures 6, 8)
    rs = J("runs/perturb-e/control/fd8-m201/reps/summary.json", ["fig06", "fig08"])
    D["reps"] = {"rows": [{"m": r["m"], "v5": r["v5lex"]["pooled"]} for r in rs["rows"]]}
    assert D["reps"]["rows"][0]["v5"]["overall"] == D["control_count"]

    # classes of lost pairs (figure 9)
    cc = J("runs/perturb-e/axes/gap/class_counts.json", ["fig09"])
    D["lost_classes"] = [{"axis": L["axis"], "level": L["level"], "role": L["role"], "cc": L["class_counts"]} for L in cc["levels"]]
    return D


# ----------------------------------------------------------------------------- style (light theme of the report style sheet)
COL = {"paper": "#f3f5f3", "surface": "#fbfbfa", "surface-2": "#eef1ee", "ink": "#111414", "ink-2": "#4c524f",
       "muted": "#7c837f", "rule": "#dde2de", "rule-strong": "#c4ccc6", "accent": "#0f5f6b", "accent-soft": "#e2eeef",
       "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100", "chart-grid": "#e1e4e0",
       "chart-axis": "#c4ccc6"}
STYLE = ("text{font-family:\"IBM Plex Sans\",system-ui,-apple-system,\"Segoe UI\",Helvetica,Arial,sans-serif}"
         ".ink{fill:var(--ink)} .ink2{fill:var(--ink-2)} .mut{fill:var(--muted)}"
         ".gl{stroke:var(--chart-grid);stroke-width:1} .axl{stroke:var(--chart-axis);stroke-width:1}"
         ".ref{stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:4 3}"
         ".f1{fill:var(--s1)} .f2{fill:var(--s2)} .f3{fill:var(--s3)} .f4{fill:var(--s4)}"
         ".st1{stroke:var(--s1)} .st2{stroke:var(--s2)} .st3{stroke:var(--s3)} .st4{stroke:var(--s4)}"
         ".finc{fill:var(--rule-strong)} .fsurf{fill:var(--surface)}"
         ".ln{fill:none;stroke-width:2}"
         ".ring{fill:none;stroke:var(--accent);stroke-width:2}")


def concrete(s):
    return re.sub(r"var\(--([a-z0-9-]+)\)", lambda m: COL[m.group(1)], s)


# ----------------------------------------------------------------------------- drawing helpers (from the report builder)
E = html.escape
AXNAME = {"n": "Replicate count", "p": "Initial-condition amplitude", "m": "Measurement-time count",
          "noise": "Measurement noise", "window": "Observation window", "estimator": "Estimator step"}
AXVAR = {"n": "N (replicates per model)", "p": "d (amplitude P = 25/d per cent)", "m": "M (times on [0, stop])",
         "noise": "&sigma; (relative state noise)", "window": "d (window [0, stop/d])",
         "estimator": "q (stencil spacing q &middot; stop/200)"}
CTL = None  # control pooled V5lex count (loss denominator), read in main()
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
D = None


def sci_t(x, n=2):
    if x == 0:
        return "0"
    a = abs(x)
    if 1e-3 <= a < 1e4:
        return f"{x:.{n + 1}g}"
    m, ex = f"{x:.{n - 1}e}".split("e")
    return f"{m}e{int(ex)}"


def k2(v):
    """noise sigma -> exponent k with sigma = 2^-k"""
    return int(round(-math.log2(v)))


def lvl_text(ax, v):
    if ax == "noise":
        return "2" + f"-{k2(v)}".translate(SUP)
    return f"{v:g}"


def _ents(s):
    return re.sub(r"&([a-zA-Z]+);", lambda m: m.group(0) if m.group(1) in ("amp", "lt", "gt", "quot", "apos") else html.unescape(m.group(0)), s)


def legend_row(items, y0):
    """Legend of the report figure (an HTML row above the plot in the report), drawn below the plot.

    items: (kind, colour variable, label); kind is "sq" (filled square), "dot" (filled circle),
    "ring" (hollow circle), "ringsq" (hollow square), "band" (translucent square), "tri" (filled
    triangle), "dia" (filled diamond) or "dash" (dashed line)."""
    x, g = 12.0, []
    for kind, c, lab in items:
        cx, cy = x + 5.5, y0 + 5.5
        if kind == "tri":
            g.append(f'<path d="M{cx:.1f},{y0:.1f} L{x + 11:.1f},{y0 + 10:.1f} L{x:.1f},{y0 + 10:.1f} Z" fill="var(--{c})"/>')
        elif kind == "dia":
            g.append(f'<path d="M{cx:.1f},{y0:.1f} L{x + 11:.1f},{cy:.1f} L{cx:.1f},{y0 + 11:.1f} L{x:.1f},{cy:.1f} Z" fill="var(--{c})"/>')
        elif kind == "dash":
            g.append(f'<line x1="{x:.1f}" y1="{cy:.1f}" x2="{x + 11:.1f}" y2="{cy:.1f}" stroke="var(--{c})" stroke-width="1.5" stroke-dasharray="3 2"/>')
        elif kind == "sq":
            g.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="11" height="11" rx="3" fill="var(--{c})"/>')
        elif kind == "band":
            g.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="11" height="11" rx="3" fill="var(--{c})" opacity="0.3"/>')
        elif kind == "dot":
            g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="var(--{c})"/>')
        elif kind == "ring":
            g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="var(--surface)" stroke="var(--{c})" stroke-width="2"/>')
        elif kind == "ringsq":
            g.append(f'<rect x="{x + 1:.1f}" y="{y0 + 1:.1f}" width="9" height="9" fill="var(--surface)" stroke="var(--{c})" stroke-width="2"/>')
        g.append(T(x + 17, y0 + 10, E(lab), "ink2", 12))
        x += 17 + 6.6 * len(lab) + 18
    return '<g class="legend">' + "".join(g) + "</g>"


LEGEND_H = 26


def svg(w, h, body, label, title, legend=None):
    if legend:
        body += legend_row(legend, h + 6)
        h += LEGEND_H
    body = concrete(_ents(body))
    css = concrete(STYLE)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{E(label)}"><title>{E(title)}</title><style>{css}</style>'
            f'<rect class="bg" x="0" y="0" width="{w}" height="{h}" fill="{COL["surface"]}"/>{body}</svg>\n')


LEGENDS = {
    "fig01": [("sq", "rule-strong", "all pairs"), ("sq", "s1", "mass action"), ("sq", "s2", "saturating")],
    "fig02": [("ring", "s2", "earlier rule"), ("dot", "s1", "V5lex")],
    "fig03": [("dot", "s1", "M = 101, N = 40"), ("dot", "s2", "M = 201, N = 20"), ("ring", "accent", "order carried to fitting"),
              ("dash", "ink-2", "1601-time reference (same colour as its round)")],
    "fig04": [("sq", "s2", "M = 51"), ("sq", "s1", "M = 101"),
              ("ring", "ink-2", "hollow, dashed: b normalized by sum phi"),
              ("dot", "ink-2", "filled, solid: b normalized by first moment")],
    "fig05": [("sq", "s1", "mass action"), ("sq", "s2", "saturating"), ("sq", "accent-soft", "at or above the bar")],
    "fig06": [("dot", "s1", "V5lex loss"), ("band", "accent", "control replicate range"), ("ring", "accent", "reported level"),
              ("ringsq", "ink-2", "comparison level")],
    "fig07": [("dot", "s1", "n, p, window"), ("sq", "s2", "m"), ("tri", "s4", "noise"), ("dia", "s3", "estimator")],
    "fig08": [("dot", "s1", "level count"), ("ring", "accent", "reported or comparison level"),
              ("band", "accent", "control replicate range")],
    "fig09": [("sq", "s1", "D data-limited"), ("sq", "s2", "S search-limited")],
}


def T(x, y, s, cls="ink2", size=11, anchor="start", weight=None, extra=""):
    wt = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}"{wt} {extra}>{s}</text>'


def tip(s):
    return f"<title>{E(s)}</title>"


# ----------------------------------------------------------------------------- figures
TITLES = {
    "fig01": "Recovered fraction by kinetic class: reference points and the control configuration fd8-m201",
    "fig02": "Full-window screen: recovered pairs per configuration under the earlier rule and under V5lex",
    "fig03": "Median target error by class: finite-difference orders at M = 101 and M = 201 against the 1601-time reference",
    "fig04": "Weak-form pilot: gate statistic against the test-function half-width",
    "fig05": "Candidate controls: recovered pairs by kinetic class under V5lex",
    "fig06": "Loss against level, six perturbation axes",
    "fig07": "Loss against the level's median target error, all {n} levels",
    "fig08": "Level counts of the three axes that stay below 0.75, against the control's replicate range",
    "fig09": "Class of each lost pair at the 12 reported and comparison levels, by kinetic class",
}


def fig_reference():
    pb, ca = D["pb"], D["ca"]
    ref, ctl = D["v5_reference"], D["cands"][CONTROL_ID]
    of111 = {"overall": 111, "mass_action": 69, "saturating": 42}
    groups = [
        ("exact dx/dt", "simulator derivative; M = 51, P = 50; previous set", ca["with"], ca["of"]),
        ("Gaussian-process dx/dt", "GP estimate; M = 51, P = 50; previous set", pb["with"], pb["of"]),
        ("1601-time reference, earlier rule", "central difference; M = 1601 on [0, stop]", ref["er"], of111),
        ("1601-time reference, V5lex", "same fits, scored by the V5lex test", ref["v5"], of111),
        ("control fd8-m201, V5lex", "order-8 finite difference; M = 201 on [0, stop], N = 20", ctl["pooled"], of111),
    ]
    W, x0, x1 = 1000, 340, 860
    rowh, gap = 17, 18
    y = 30
    body = []
    H_plot = len(groups) * (3 * rowh + gap)
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        x = x0 + (x1 - x0) * t
        body.append(f'<line x1="{x}" y1="18" x2="{x}" y2="{18 + H_plot + 4}" class="gl"/>')
        body.append(T(x, 14, f"{t:.2f}", "mut", 10.5, "middle"))
    xb = x0 + (x1 - x0) * 0.75
    classes = [("overall", "finc", "all"), ("mass_action", "f1", "mass action"), ("saturating", "f2", "saturating")]
    for g, sub, c, dn in groups:
        body.append(T(12, y + rowh * 1.0, E(g), "ink", 12, weight=600))
        body.append(T(12, y + rowh * 2.0, E(sub), "mut", 10.5))
        for k, cls, lab in classes:
            frac = c[k] / dn[k]
            wbar = (x1 - x0) * frac
            body.append(f'<rect x="{x0}" y="{y}" width="{wbar:.1f}" height="{rowh - 3}" rx="3" class="{cls}">'
                        f'{tip(f"{g}: {lab} {c[k]} of {dn[k]} = {frac:.3f}")}</rect>')
            body.append(T(x0 - 6, y + rowh - 6, lab, "ink2", 10.5, "end"))
            body.append(T(x0 + wbar + 6, y + rowh - 6, f"{c[k]} / {dn[k]}  ({frac:.3f})", "ink2", 10.5))
            y += rowh
        y += gap
    body.append(f'<line x1="{xb}" y1="18" x2="{xb}" y2="{y - gap + 4}" class="ref"/>')
    body.append(T(xb + 4, y - gap + 16, "0.75 bar", "ink2", 10.5))
    body.append(T(x0, y - gap + 32, "fraction of (sample, equation) pairs recovered", "mut", 10.5))
    return svg(W, y - gap + 40, "".join(body), "Recovered fraction by kinetic class at the reference points and the control configuration fd8-m201",
               TITLES["fig01"], LEGENDS["fig01"])


def fig_screen():
    rows = D["screen"]
    Ms = [11, 51, 101]
    order = [(n, d) for n in (10, 50, 100) for d in (1, 2, 5, 10)]
    W = 1000
    pw, gapx, ox0 = 280, 26, 62
    ph, gapy, oy0 = 160, 46, 30
    body = []
    for ri, (key, lab, top, bar) in enumerate([("mass_action", "mass action, of 69", 69, 52), ("saturating", "saturating, of 42", 42, 32)]):
        oy = oy0 + ri * (ph + gapy)
        Y = lambda v: oy + ph - ph * v / top
        body.append(T(12, oy - 10, lab, "ink", 12, weight=600))
        for ci, M in enumerate(Ms):
            ox = ox0 + ci * (pw + gapx)
            if ri == 0:
                body.append(T(ox + pw / 2, 16, f"M = {M}", "ink", 12, "middle", 600))
            ticks = [0, 20, 40, 60] if top == 69 else [0, 10, 20, 30, 40]
            for t in ticks:
                body.append(f'<line x1="{ox}" y1="{Y(t):.1f}" x2="{ox + pw}" y2="{Y(t):.1f}" class="gl"/>')
                if ci == 0:
                    body.append(T(ox - 6, Y(t) + 4, str(t), "mut", 10, "end"))
            body.append(f'<line x1="{ox}" y1="{Y(bar):.1f}" x2="{ox + pw}" y2="{Y(bar):.1f}" class="ref"/>')
            if ci == 2:
                body.append(T(ox + pw + 4, Y(bar) + 4, f"bar {bar}", "ink2", 10))
            step = pw / 12
            for i, (n, d) in enumerate(order):
                r = [x for x in rows if x["M"] == M and x["N"] == n and x["d"] == d][0]
                x = ox + step * (i + 0.5) + (i // 4) * 0
                er, v5 = r["own"][key], r["v5"][key]
                t = (f'{r["config"]} (M = {M}, N = {n}, P = {r["P"]:g}): {lab.split(",")[0]} earlier rule {er}, V5lex {v5}; '
                     f'rows/eq {r["rows"]}; median e {r["median_e"]:.3g}')
                body.append(f'<line x1="{x:.1f}" y1="{Y(er):.1f}" x2="{x:.1f}" y2="{Y(v5):.1f}" stroke="var(--ink-2)" stroke-width="1.2"/>')
                body.append(f'<circle cx="{x:.1f}" cy="{Y(er):.1f}" r="4" class="fsurf" stroke="var(--s2)" stroke-width="2">{tip(t)}</circle>')
                body.append(f'<circle cx="{x:.1f}" cy="{Y(v5):.1f}" r="4" class="f1">{tip(t)}</circle>')
                if ri == 1:
                    body.append(T(x, oy + ph + 14, str(d), "ink2", 9.5, "middle"))
            if ri == 1:
                for gi, n in enumerate((10, 50, 100)):
                    gx = ox + step * (gi * 4 + 2)
                    body.append(T(gx, oy + ph + 28, f"N = {n}", "mut", 10, "middle"))
                    if gi:
                        sx = ox + step * gi * 4
                        body.append(f'<line x1="{sx:.1f}" y1="{oy}" x2="{sx:.1f}" y2="{oy + ph + 20}" stroke="var(--rule)" stroke-width="1"/>')
            else:
                for gi in (1, 2):
                    sx = ox + step * gi * 4
                    body.append(f'<line x1="{sx:.1f}" y1="{oy}" x2="{sx:.1f}" y2="{oy + ph}" stroke="var(--rule)" stroke-width="1"/>')
    Ht = oy0 + 2 * ph + gapy + 44
    body.append(T(ox0 + (3 * pw + 2 * gapx) / 2, Ht - 2, "d (amplitude P = 25/d per cent) within each N group", "mut", 10.5, "middle"))
    return svg(W, Ht + 4, "".join(body), "Full-window screen: recovered counts per configuration under both rules", TITLES["fig02"], LEGENDS["fig02"])


def ps(d, key):
    return " / ".join(str(d[s][key]) for s in SAMPLES)


def fig_cands():
    rows = [(c, D["cands"][c]) for c in CANDS]
    W = 1000
    lab_w = 210
    pw, gap = 340, 50
    rowh = 34
    top = 42
    H = top + len(rows) * rowh + 52
    b = []
    for pi, (key, title, hi, bar) in enumerate((("mass_action", "mass action, of 69 pairs", 69, 52), ("saturating", "saturating, of 42 pairs", 42, 32))):
        ox = lab_w + pi * (pw + gap)
        X = lambda v: ox + pw * v / hi
        b.append(T(ox, 18, title, "ink", 12.5, weight=600))
        b.append(f'<rect x="{X(bar):.1f}" y="{top - 10}" width="{ox + pw - X(bar):.1f}" height="{len(rows) * rowh}" fill="var(--accent-soft)"/>')
        for v in range(0, hi + 1, 10):
            b.append(f'<line x1="{X(v):.1f}" y1="{top - 10}" x2="{X(v):.1f}" y2="{top + len(rows) * rowh - 10}" class="gl"/>')
            b.append(T(X(v), H - 30, str(v), "mut", 10.5, "middle"))
        b.append(f'<line x1="{X(bar):.1f}" y1="{top - 10}" x2="{X(bar):.1f}" y2="{top + len(rows) * rowh - 10}" class="ref"/>')
        b.append(T(X(bar) + 4, top - 14, f"bar {bar}", "ink2", 10.5))
        y = top + 4
        for c, r in rows:
            if pi == 0:
                b.append(T(lab_w - 14, y + 4, E(c) + (" (adopted)" if c == CONTROL_ID else ""), "ink", 12, "end", 600))
                b.append(T(lab_w - 14, y + 17, f"M = {r['M']}, N = {r['N']}, order {r['p']}", "mut", 10, "end"))
            v = r["pooled"][key]
            cls = "f1" if key == "mass_action" else "f2"
            pss = ps(r["per_sample"], key)
            tt = f"{c}: {key} {v} of {hi}; per sample {pss}"
            b.append(f'<rect x="{X(0):.1f}" y="{y - 7}" width="{X(v) - X(0):.1f}" height="14" rx="3" class="{cls}">'
                     f'{tip(tt)}</rect>')
            b.append(T(X(v) + 6, y + 4, f"{v}  ({pss})", "ink2", 10.5))
            y += rowh
    b.append(T(lab_w + pw + gap / 2, H - 8, "pairs recovered under V5lex, pooled over samples s80007, s80008, s80009 (per-sample counts in brackets); shaded: at or above the bar",
               "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "Candidate controls: recovered pairs by kinetic class against the bars", TITLES["fig05"], LEGENDS["fig05"])


def fig_pilot():
    P1, P2 = D["pilot"]["m101"], D["pilot"]["m201"]
    W, H = 1000, 330
    pw, gap, ox0 = 400, 90, 80
    y0, y1 = 270, 34
    lo, hi = -5.5, -1
    orders = ["fd2", "fd4", "fd6", "fd8"]
    b = []
    for pi, (cls, title) in enumerate((("saturating", "saturating (42 pairs): the carry rule reads this median"), ("mass_action", "mass action (69 pairs)"))):
        ox = ox0 + pi * (pw + gap)
        X = lambda i: ox + 20 + (pw - 40) * i / 3
        Y = lambda v: y0 - (y0 - y1) * (math.log10(v) - lo) / (hi - lo)
        b.append(T(ox, 18, title, "ink", 12, weight=600))
        for k in range(-5, 0):
            b.append(f'<line x1="{ox}" y1="{Y(10 ** k):.1f}" x2="{ox + pw}" y2="{Y(10 ** k):.1f}" class="gl"/>')
            b.append(T(ox - 6, Y(10 ** k) + 4, f"1e{k}", "mut", 10, "end"))
        for i, o in enumerate(orders):
            b.append(T(X(i), y0 + 18, f"p = {o[2:]}", "ink2", 11, "middle"))
        for P, sc, fc, col, lab in ((P1, "st1", "f1", "s1", "M = 101, N = 40"), (P2, "st2", "f2", "s2", "M = 201, N = 20")):
            vals = [P["variants"][o][cls] for o in orders]
            pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
            b.append(f'<polyline points="{pts}" class="ln {sc}"/>')
            for i, v in enumerate(vals):
                b.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4.5" class="{fc}">{tip(f"{lab}, p = {orders[i][2:]}: median e {v:.3g}")}</circle>')
                if int(orders[i][2:]) in P["carried"]:
                    b.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="8.5" class="ring"/>')
            ref = P["variants"]["ref1601"][cls]
            b.append(f'<line x1="{ox}" y1="{Y(ref):.1f}" x2="{ox + pw}" y2="{Y(ref):.1f}" stroke="var(--{col})" stroke-width="1.2" stroke-dasharray="5 4">{tip(f"{lab}: 1601-time second-order reference, median e {ref:.3g}")}</line>')
    b.append(T(30, (y0 + y1) / 2, "median relative target error e (log)", "mut", 10.5, "middle", extra=f'transform="rotate(-90 30 {(y0 + y1) / 2})"'))
    b.append(T(W / 2, H - 8, "finite-difference order p on the sample's own times; dashed: second-order difference on the same replicates' 1601-time states at the same retained times (reported only)", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "Stage (a) pilots: median target error by order and kinetic class", TITLES["fig03"], LEGENDS["fig03"])


def fig_weak_gate():
    G = D["weak_pilot"]
    W, H, x0, x1, y0, y1 = 1000, 300, 90, 640, 250, 24
    lo, hi = -0.5, 2.5
    Hs = ["3", "5", "8"]
    X = lambda i: x0 + (x1 - x0) * i / 2
    Y = lambda v: y0 - (y0 - y1) * (math.log10(v) - lo) / (hi - lo)
    b = []
    for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200):
        b.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" class="{"ref" if v == 2 else "gl"}"/>')
        b.append(T(x0 - 6, Y(v) + 4, f"{v:g}", "mut", 10.5, "end"))
    b.append(T(x0 + 6, Y(2) - 5, "gate 2", "ink2", 10.5))
    for i, h in enumerate(Hs):
        b.append(T(X(i), y0 + 18, f"H = {h}", "ink2", 11, "middle"))
    # sum_phi: b_l = -phi'(l/H) / (H dt sum_m phi(m/H)); first_moment: b_l = -phi'(l/H) / (dt sum_m (-m phi'(m/H)))
    series = [("m51", "sum_phi", "f2", "st2", "4 3", "M = 51, b normalized by sum phi"),
              ("m101", "sum_phi", "f1", "st1", "4 3", "M = 101, b normalized by sum phi"),
              ("m51", "first_moment", "f2", "st2", "0", "M = 51, b normalized by first moment"),
              ("m101", "first_moment", "f1", "st1", "0", "M = 101, b normalized by first moment")]
    ends = sorted(((G[m][k]["8"], lab) for m, k, _, _, _, lab in series), reverse=True)
    lab_y, last = {}, -1e9
    for v, lab in ends:
        y_ = max(Y(v) + 4, last + 14)
        lab_y[lab] = y_
        last = y_
    for m, k, fc, sc, dash, lab in series:
        vals = [G[m][k][h] for h in Hs]
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        b.append(f'<polyline points="{pts}" class="ln {sc}" stroke-dasharray="{dash}"/>')
        for i, v in enumerate(vals):
            hollow = k == "sum_phi"
            b.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4.5" class="{"fsurf" if hollow else fc}" stroke="var(--{"s2" if m == "m51" else "s1"})" stroke-width="2">{tip(f"{lab}, H = {Hs[i]}: {v:.4g}")}</circle>')
        b.append(f'<line x1="{x1 + 6}" y1="{Y(vals[-1]):.1f}" x2="{x1 + 20}" y2="{lab_y[lab] - 4:.1f}" stroke="var(--rule-strong)" stroke-width="1"/>')
        b.append(T(x1 + 24, lab_y[lab], f"{lab}: {vals[-1]:.3f}", "ink2", 10.5))
    b.append(T(24, (y0 + y1) / 2, "median e_w / e_control, saturating (log)", "mut", 10.5, "middle", extra=f'transform="rotate(-90 24 {(y0 + y1) / 2})"'))
    return svg(W, H, "".join(b), "Weak-form pilot gate values against the test-function half-width H", TITLES["fig04"], LEGENDS["fig04"])


def loss_panel(ax, ox, oy, pw, ph):
    A = D["axes"][ax]
    lv = A["levels"]
    n = len(lv) + 1
    ylo, yhi = -0.1, 1.0
    X = lambda i: ox + 34 + (pw - 52) * i / (n - 1)
    Y = lambda l: oy + ph - 42 - (ph - 72) * (l - ylo) / (yhi - ylo)
    b = []
    b.append(T(ox, oy + 14, f"{AXNAME[ax]} axis", "ink", 12, weight=600))
    reps = [r["v5"]["overall"] for r in D["reps"]["rows"]]
    band_lo, band_hi = 1 - max(reps) / CTL, 1 - min(reps) / CTL
    b.append(f'<rect x="{ox + 26}" y="{Y(band_hi):.1f}" width="{pw - 36}" height="{max(Y(band_lo) - Y(band_hi), 1.5):.1f}" fill="var(--accent)" opacity="0.22">'
             f'{tip(f"control replicate range: counts {min(reps)} to {max(reps)}, loss {band_lo:.3f} to {band_hi:.3f}")}</rect>')
    for t in [0, 0.25, 0.5, 0.75, 1]:
        b.append(f'<line x1="{ox + 26}" y1="{Y(t):.1f}" x2="{ox + pw - 10}" y2="{Y(t):.1f}" class="{"ref" if t == 0.75 else "gl"}"/>')
        b.append(T(ox + 22, Y(t) + 4, f"{t:g}", "mut", 10, "end"))
    pts = [(X(0), Y(0))] + [(X(i + 1), Y(L["loss"])) for i, L in enumerate(lv)]
    b.append('<polyline class="ln st1" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
    b.append(f'<circle cx="{X(0):.1f}" cy="{Y(0):.1f}" r="4.5" class="fsurf" stroke="var(--ink-2)" stroke-width="1.5">{tip(f"control {CONTROL_ID}: loss 0 by definition ({CTL} of 111 under V5lex)")}</circle>')
    b.append(T(X(0), oy + ph - 24, "ctl", "mut", 10, "middle"))
    for i, L in enumerate(lv):
        x, y = X(i + 1), Y(L["loss"])
        tt = f'{L["name"]}: V5lex {L["pooled"]["overall"]} of 111 ({L["pooled"]["mass_action"]}/{L["pooled"]["saturating"]}), loss {L["loss"]:.3f}'
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f1">{tip(tt)}</circle>')
        if L["name"] == A["reported"]:
            b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" class="ring"/>')
        if L["name"] == A["comparison"]:
            b.append(f'<rect x="{x - 7.5:.1f}" y="{y - 7.5:.1f}" width="15" height="15" fill="none" stroke="var(--ink-2)" stroke-width="1.5"/>')
        b.append(T(x, oy + ph - 24, lvl_text(ax, L["value"]), "ink2", 9.5 if ax in ("noise", "window") else 10, "middle"))
    b.append(T(ox + pw / 2, oy + ph - 7, AXVAR[ax] + " &rarr; more severe", "mut", 10, "middle"))
    return "".join(b)


def fig_loss():
    W, pw, ph = 1020, 330, 250
    body = []
    for i, ax in enumerate(AX):
        body.append(loss_panel(ax, 10 + (i % 3) * (pw + 10), 6 + (i // 3) * (ph + 14), pw, ph))
    return svg(W, 2 * ph + 26, "".join(body), "Loss against level for the six axes", TITLES["fig06"], LEGENDS["fig06"])


def fig_band():
    axes = [("n", "replicate-count axis"), ("p", "initial-condition amplitude axis"), ("window", "observation-window axis")]
    reps = [r["v5"]["overall"] for r in D["reps"]["rows"]]
    allv = reps + [L["pooled"]["overall"] for a, _ in axes for L in D["axes"][a]["levels"]]
    lo, hi = 5 * (min(allv) // 5) - 2, 5 * (max(allv) // 5 + 1) + 1
    W, x0, x1 = 1000, 300, 900
    X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
    rowh, grp = 17, 26
    nrows = len(reps) + sum(len(D["axes"][a]["levels"]) for a, _ in axes)
    H = 20 + nrows * rowh + (len(axes) + 1) * grp + 40
    b = []
    b.append(f'<rect x="{X(min(reps)):.1f}" y="14" width="{X(max(reps)) - X(min(reps)):.1f}" height="{H - 52}" fill="var(--accent)" opacity="0.16"/>')
    for v in range(int(lo) + (5 - int(lo) % 5) % 5, int(hi) + 1, 5):
        b.append(f'<line x1="{X(v):.1f}" y1="14" x2="{X(v):.1f}" y2="{H - 38}" class="gl"/>')
        b.append(T(X(v), H - 24, str(v), "mut", 10.5, "middle"))
    y = 20
    b.append(T(12, y + 10, f"control {CONTROL_ID}, variance replicates", "ink", 12, weight=600))
    y += grp
    for m, v in enumerate(reps):
        b.append(T(x0 - 10, y + 4, f"m = {m}" + (" (reported run)" if m == 0 else ""), "ink2", 11, "end"))
        b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="var(--rule)" stroke-width="1"/>')
        b.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="5" class="{"f1" if m == 0 else "fsurf"}" stroke="var(--s1)" stroke-width="2">{tip(f"control m = {m}: {v} of 111")}</circle>')
        b.append(T(X(v) + 10, y + 4, str(v), "ink2", 10))
        y += rowh
    for ax, lab in axes:
        A = D["axes"][ax]
        b.append(T(12, y + 10, lab, "ink", 12, weight=600))
        y += grp
        for L in A["levels"]:
            v = L["pooled"]["overall"]
            role = " (reported)" if L["name"] == A["reported"] else (" (comparison)" if L["name"] == A["comparison"] else "")
            b.append(T(x0 - 10, y + 4, E(L["name"]) + role, "ink2", 11, "end"))
            b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="var(--rule)" stroke-width="1"/>')
            tt = f"{ax} {L['name']}: {v} of 111{role}"
            b.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="5" class="f1">{tip(tt)}</circle>')
            if role:
                b.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="8.5" class="ring"/>')
            b.append(T(X(v) + 11, y + 4, str(v), "ink2", 10))
            y += rowh
    b.append(T((x0 + x1) / 2, H - 6, f"pairs recovered under V5lex, of 111 (axis from {lo:g}); shaded: control replicate range {min(reps)} to {max(reps)}", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "Level counts of the three axes that stay below 0.75 against the control replicate range", TITLES["fig08"], LEGENDS["fig08"])


def fig_loss_e():
    W, H, x0, x1, y0, y1 = 1000, 340, 70, 960, 288, 26
    lo, hi = -5, 0.5
    X = lambda e: x0 + (x1 - x0) * (math.log10(e) - lo) / (hi - lo)
    Y = lambda l: y0 - (y0 - y1) * (l + 0.1) / 1.1
    b = []
    for k in range(lo, 1):
        b.append(f'<line x1="{X(10 ** k):.1f}" y1="{y1}" x2="{X(10 ** k):.1f}" y2="{y0}" class="gl"/>')
        b.append(T(X(10 ** k), y0 + 16, f"1e{k}", "mut", 10.5, "middle"))
    for t in [0, 0.25, 0.5, 0.75, 1]:
        b.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x1}" y2="{Y(t):.1f}" class="{"ref" if t == 0.75 else "gl"}"/>')
        b.append(T(x0 - 6, Y(t) + 4, f"{t:.2f}", "mut", 10.5, "end"))
    ce = D["control_median_e"]
    b.append(f'<line x1="{X(ce):.1f}" y1="{y1}" x2="{X(ce):.1f}" y2="{y0}" stroke="var(--accent)" stroke-width="1.5"/>')
    b.append(T(X(ce) + 4, y1 + 10, f"control median e {sci_t(ce)}", "ink2", 10.5))
    for ax in AX:
        pts_ = []
        for L in D["axes"][ax]["levels"]:
            e = L["median_e"]
            x, y = X(e), Y(L["loss"])
            pts_.append((x, y))
            t = f'{ax} {L["name"]}: median e {e:.3g}, loss {L["loss"]:.3f} ({L["pooled"]["overall"]} of 111)'
            if ax == "m":
                b.append(f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" class="f2">{tip(t)}</rect>')
            elif ax == "noise":
                b.append(f'<path d="M{x:.1f},{y - 5.5:.1f} L{x + 5:.1f},{y + 3.5:.1f} L{x - 5:.1f},{y + 3.5:.1f} Z" class="f4">{tip(t)}</path>')
            elif ax == "estimator":
                b.append(f'<path d="M{x:.1f},{y - 5.5:.1f} L{x + 5.5:.1f},{y:.1f} L{x:.1f},{y + 5.5:.1f} L{x - 5.5:.1f},{y:.1f} Z" class="f3">{tip(t)}</path>')
            else:
                b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f1" opacity="0.85">{tip(t)}</circle>')
        if ax in ("m", "noise", "estimator"):
            sc = {"m": "st2", "noise": "st4", "estimator": "st3"}[ax]
            b.insert(0, f'<polyline class="ln {sc}" stroke-width="1" opacity="0.6" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_) + '"/>')
    b.append(T((x0 + x1) / 2, H - 6, "median relative target error e of the level over its 111 pairs (log scale)", "mut", 10.5, "middle"))
    b.append(T(14, (y0 + y1) / 2, "loss", "mut", 10.5, "middle", extra=f'transform="rotate(-90 14 {(y0 + y1) / 2})"'))
    n_lv = sum(len(D["axes"][a]["levels"]) for a in AX)
    return svg(W, H, "".join(b), f"Loss against median target error across all {n_lv} levels", TITLES["fig07"].format(n=n_lv),
               LEGENDS["fig07"])


def fig_lost_classes():
    lv = D["lost_classes"]
    W = 1000
    lab_w, pw, gap = 190, 350, 40
    top = max(max(L["cc"][c]["n"] for L in lv) for c in ("mass_action", "saturating"))
    top = 10 * (top // 10 + 1)
    rowh = 24
    H = 40 + len(lv) * rowh + 44
    b = []
    for pi, (cls, title) in enumerate((("mass_action", "mass action"), ("saturating", "saturating"))):
        ox = lab_w + pi * (pw + gap)
        X = lambda v: ox + pw * v / top
        b.append(T(ox, 16, f"{title}: lost pairs by class", "ink", 12, weight=600))
        for v in range(0, top + 1, 10):
            b.append(f'<line x1="{X(v):.1f}" y1="24" x2="{X(v):.1f}" y2="{H - 38}" class="gl"/>')
            b.append(T(X(v), H - 24, str(v), "mut", 10.5, "middle"))
        y = 30
        for L in lv:
            if pi == 0:
                lab = f'{L["axis"]} {L["level"]} ({L["role"][:3]}.)'
                b.append(T(lab_w - 10, y + 13, E(lab), "ink2", 11, "end"))
            c = L["cc"][cls]
            xx = X(0)
            for k, fc in (("D", "f1"), ("S", "f2")):
                v = c[k]
                if v:
                    wv = X(v) - X(0)
                    b.append(f'<rect x="{xx:.1f}" y="{y}" width="{max(wv - 2, 1.5):.1f}" height="17" rx="2" class="{fc}">'
                             + tip(f'{L["axis"]} {L["level"]} {cls}: {k} {v} of {c["n"]} lost') + '</rect>')
                    xx += wv
            b.append(T(xx + 5, y + 13, f'{c["D"]} D &middot; {c["S"]} S' if c["n"] else "0", "ink2", 10))
            y += rowh
    b.append(T(W / 2, H - 6, f"lost pairs at the level: recovered at the control {CONTROL_ID} under V5lex and not at the level", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "V5lex classes of lost pairs by kinetic class", TITLES["fig09"], LEGENDS["fig09"])


FIGS = [
    ("fig01", "fig01_recovery_reference_points.svg", fig_reference),
    ("fig02", "fig02_full_window_screen_counts.svg", fig_screen),
    ("fig03", "fig03_candidate_target_error.svg", fig_pilot),
    ("fig04", "fig04_weak_form_gate.svg", fig_weak_gate),
    ("fig05", "fig05_candidate_controls.svg", fig_cands),
    ("fig06", "fig06_axis_loss_by_level.svg", fig_loss),
    ("fig07", "fig07_loss_vs_target_error.svg", fig_loss_e),
    ("fig08", "fig08_level_counts_vs_replicates.svg", fig_band),
    ("fig09", "fig09_lost_pair_classes.svg", fig_lost_classes),
]


def main():
    global ROOT, D, CTL
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(here.parent), help="archive (or original project) root; default: parent of figures/")
    ap.add_argument("--out", default=None, help="output directory; default: <root>/figures/out")
    ap.add_argument("--list-inputs", action="store_true", help="print the data files each figure reads")
    a = ap.parse_args()
    ROOT = Path(a.root).resolve()
    out = Path(a.out).resolve() if a.out else ROOT / "figures/out"
    D = collect()
    CTL = D["control_count"]
    out.mkdir(parents=True, exist_ok=True)
    missing = 0
    for key, name, fn in FIGS:
        try:
            text = fn()
        except FileNotFoundError as exc:
            print("skipped", name, "-", exc)
            missing += 1
            continue
        (out / name).write_text(text, encoding="utf-8")
        print("wrote", out / name)
    if a.list_inputs:
        for key, name, _ in FIGS:
            print(name)
            for p in READ.get(key, []):
                print("   ", p)
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
