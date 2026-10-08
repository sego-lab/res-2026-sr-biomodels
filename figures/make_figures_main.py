"""Regenerate the nine figures of the main study report as standalone SVG files.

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
WHATIF2 = "runs/perturb-d/v5lex-prototype/whatif2_summary.json"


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

    # V5lex and earlier-rule pooled counts of the stored fits (figures 1, 2, 5)
    v5 = J("runs/perturb-d/v5lex/summary.json", ["fig01", "fig02", "fig05"])
    v5rows = {r["config_id"]: r for r in v5["rows"]}
    D["v5_cands"] = {c: {"v5": v5rows[c]["v5lex"]["pooled"], "er": v5rows[c]["earlier_rule"]["stored"]["pooled"]}
                     for c in ("control", "m51-n80", "m101-n40")}

    # full-window screen (figures 2, 5)
    scr = J("runs/perturb-d/screen/summary.json", ["fig02", "fig05"])
    screen = []
    for r in scr["rows"]:
        c = r["config_id"]
        vr = v5rows[c]
        er = vr["earlier_rule"]["stored"]["pooled"]
        assert er["mass_action"] == r["own"]["sum_j"]["mass_action"] and er["saturating"] == r["own"]["sum_j"]["saturating"], c
        screen.append({"config": c, "M": r["M"], "N": r["N"], "d": r["d"], "P": r["P"], "rows": r["rows_per_equation"],
                   "own": r["own"]["sum_j"], "v5": vr["v5lex"]["pooled"], "median_e": r["target_error"]["median_e"]})
    D["screen"] = screen

    # V5lex prototype scores of perturb-c's full-window M = 201, 401, 801 fits (figure 5)
    # (the only stored source of these three V5lex counts); figure 5 is skipped with a message if it is absent
    try:
        w2 = J(WHATIF2, ["fig05"])
    except FileNotFoundError as exc:
        D["whatif2"] = exc
    else:
        D["whatif2"] = {c: {"stored": w2["configurations"][c]["stored"], "v5lex": w2["configurations"][c]["V5lex_tol0.001"]}
                        for c in ("control", "pc-m801", "pc-m401", "pc-m201", "m51-n80", "m101-n40")}
        for c in ("control", "m51-n80", "m101-n40"):
            a, b = D["whatif2"][c]["v5lex"], D["v5_cands"][c]["v5"]
            assert (a["mass_action"], a["saturating"]) == (b["mass_action"], b["saturating"]), c

    # early-window target-error pilot (figure 3)
    ep = J("runs/perturb-d/early/pilot.json", ["fig03"])
    early_p = {"control": ep["summary"]["control"]}
    for c in ep["configurations"]:
        early_p[c["config_id"]] = c["summary"]
    D["early_pilot"] = early_p

    # early-window fitted configurations: target error of the control m101-n40 (figure 7)
    es = J("runs/perturb-d/early/summary.json", ["fig07"])
    D["early"] = [{"config": r["config_id"], "median_e": r["target_error"]["median_e"]} for r in es["rows"]]

    # weak-form no-fit pilot under the two derivative-weight normalizations (figure 4)
    wp1 = J("runs/perturb-d/weak/pilot-r1.json", ["fig04"])
    wp0 = J("runs/perturb-d/weak/pilot.json", ["fig04"])
    D["weak_pilot"] = {m: {"first_moment": wp1["selection"][m]["median_e_w_over_e_control_saturating"],
                         "sum_phi": wp0["selection"][m]["median_e_w_over_e_control_saturating"]} for m in ("m51", "m101")}

    # perturbation axes (figures 6, 7, 8)
    axes = {}
    for a in AX:
        s = J(f"runs/perturb-d/axes/{a}/summary.json", ["fig06", "fig07"] + (["fig08"] if a in ("n", "p", "window") else []))
        levels = []
        for nm in s["decision"]["order_mildest_to_most_severe"]:
            L = s["levels"][nm]
            levels.append({"name": nm, "value": L["value"], "pooled": L["pooled"], "loss": L["loss"],
                           "median_e": L["median_e"], "pc_form": L["perturb_c_form"]["with_output_step"]})
        axes[a] = {"reported": s["reported_level"], "comparison": s["comparison_level"], "levels": levels}
    D["axes"] = axes
    D["axis_control_er"] = D["v5_cands"]["m101-n40"]["er"]
    READ["fig06"].append("runs/perturb-d/v5lex/summary.json")

    # control replicates (figures 6, 8)
    rs = J("runs/perturb-d/control/m101-n40/reps/summary.json", ["fig06", "fig08"])
    D["reps"] = {"rows": [{"m": r["m"], "v5": r["v5lex"]["pooled"]} for r in rs["rows"]]}
    assert [r["v5"]["overall"] for r in D["reps"]["rows"]] == [97, 100, 100]

    # classes of lost pairs (figure 9)
    cc = J("runs/perturb-d/axes/gap/class_counts.json", ["fig09"])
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
          "noise": "Measurement noise", "window": "Observation window", "estimator": "Central-difference step"}
AXVAR = {"n": "N (trajectories per model)", "p": "d (amplitude P = 25/d per cent)", "m": "M (times on [0, 100 dt_c])",
         "noise": "&sigma; (relative state noise)", "window": "d (window [0, 100 dt_c / d])", "estimator": "q = h / dt_c"}
CTL = 97  # control pooled V5lex count (loss denominator)
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
D = None
CTL_ER = None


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
    "ring" (hollow circle), "ringsq" (hollow square) or "band" (translucent square)."""
    x, g = 12.0, []
    for kind, c, lab in items:
        cx, cy = x + 5.5, y0 + 5.5
        if kind == "sq":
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
    "fig03": [("dot", "s1", "mass action"), ("sq", "s2", "saturating")],
    "fig04": [("sq", "s2", "M = 51"), ("sq", "s1", "M = 101"),
              ("ring", "ink-2", "hollow, dashed: b normalized by sum phi"),
              ("dot", "ink-2", "filled, solid: b normalized by first moment")],
    "fig05": [("ring", "s2", "earlier rule"), ("dot", "s1", "V5lex"), ("sq", "accent-soft", "at or above the bar"),
              ("none", "ink-2", "* prototype V5lex score (dashed connector)")],
    "fig06": [("dot", "s1", "V5lex loss"), ("ringsq", "s2", "earlier rule beside (derived)"),
              ("band", "accent", "control replicate range"), ("ring", "accent", "reported level"),
              ("ringsq", "ink-2", "comparison level")],
    "fig07": [("sq", "s2", "m, noise, estimator"), ("dot", "s1", "n, p, window")],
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
    "fig01": "Recovered fraction by kinetic class: reference points and the control configuration m101-n40",
    "fig02": "Full-window screen: recovered pairs per configuration under the earlier rule and under V5lex",
    "fig03": "Median target error by class: early-window candidates against the 1601-time reference and two full-window grids",
    "fig04": "Weak-form pilot: gate statistic against the test-function half-width",
    "fig05": "Candidate controls: earlier rule and V5lex on the same stored fits",
    "fig06": "Loss against level, six perturbation axes",
    "fig07": "Loss against the level's median target error, all 44 levels",
    "fig08": "Level counts of the three axes that stay below 0.75, against the control's replicate range",
    "fig09": "Class of each lost pair at the 12 reported and comparison levels, by kinetic class",
}


def fig_reference():
    pb, ca = D["pb"], D["ca"]
    v5c, v5d = D["v5_cands"]["control"], D["v5_cands"]["m101-n40"]
    of111 = {"overall": 111, "mass_action": 69, "saturating": 42}
    groups = [
        ("exact dx/dt", "simulator derivative; M = 51, P = 50; previous set", ca["with"], ca["of"]),
        ("Gaussian-process dx/dt", "GP estimate; M = 51, P = 50; previous set", pb["with"], pb["of"]),
        ("1601-time reference, earlier rule", "central difference; M = 1601 on [0, stop]", {"overall": 99, "mass_action": 63, "saturating": 36}, of111),
        ("1601-time reference, V5lex", "same fits, scored by the V5lex test", v5c["v5"], of111),
        ("control m101-n40, earlier rule", "central difference; first 101 times", v5d["er"], of111),
        ("control m101-n40, V5lex", "same fits, scored by the V5lex test", v5d["v5"], of111),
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
    return svg(W, y - gap + 40, "".join(body), "Recovered fraction by kinetic class at the reference points and the control configuration m101-n40",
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


def fig_cands():
    W2 = D["whatif2"]
    if isinstance(W2, Exception):
        raise W2
    scr_rows = {r["config"]: r for r in D["screen"]}
    rows = [("1601-time reference", W2["control"]["stored"], W2["control"]["v5lex"], False),
            ("reference axis, M = 801", W2["pc-m801"]["stored"], W2["pc-m801"]["v5lex"], True),
            ("reference axis, M = 401", W2["pc-m401"]["stored"], W2["pc-m401"]["v5lex"], True),
            ("reference axis, M = 201", W2["pc-m201"]["stored"], W2["pc-m201"]["v5lex"], True),
            ("early window m51-n80", D["v5_cands"]["m51-n80"]["er"], D["v5_cands"]["m51-n80"]["v5"], False),
            ("early window m101-n40 (adopted)", D["v5_cands"]["m101-n40"]["er"], D["v5_cands"]["m101-n40"]["v5"], False)]
    for c in ("m101-n10-d1", "m101-n50-d1", "m101-n50-d2", "m101-n100-d1"):
        rows.append((f"full window {c}", scr_rows[c]["own"], scr_rows[c]["v5"], False))
    W = 1000
    lab_w = 250
    panels = [("mass_action", "mass action, of 69", 35, 69, 52), ("saturating", "saturating, of 42", 0, 42, 32)]
    pw, gap = 300, 40
    rowh = 28
    top = 40
    H = top + len(rows) * rowh + 44
    b = []
    for pi, (key, title, lo, hi, bar) in enumerate(panels):
        ox = lab_w + pi * (pw + gap)
        X = lambda v: ox + pw * (v - lo) / (hi - lo)
        b.append(T(ox, 16, title, "ink", 12, weight=600))
        b.append(f'<rect x="{X(bar):.1f}" y="{top - 8}" width="{ox + pw - X(bar):.1f}" height="{len(rows) * rowh}" fill="var(--accent-soft)"/>')
        step = 5 if key == "mass_action" else 10
        v = lo
        while v <= hi:
            b.append(f'<line x1="{X(v):.1f}" y1="{top - 8}" x2="{X(v):.1f}" y2="{top + len(rows) * rowh - 8}" class="gl"/>')
            b.append(T(X(v), H - 26, str(v), "mut", 10.5, "middle"))
            v += step
        b.append(f'<line x1="{X(bar):.1f}" y1="{top - 8}" x2="{X(bar):.1f}" y2="{top + len(rows) * rowh - 8}" class="ref"/>')
        b.append(T(X(bar) + 3, top - 12, f"bar {bar}", "ink2", 10))
        y = top + 6
        for lab, er, v5, proto in rows:
            if pi == 0:
                b.append(T(lab_w - 12, y + 4, E(lab) + (" *" if proto else ""), "ink2", 11, "end"))
            a, c = er[key], v5[key]
            tt = f"{lab}: {title.split(',')[0]} earlier rule {a}, V5lex {c}" + (" (prototype score)" if proto else "")
            b.append(f'<line x1="{X(a):.1f}" y1="{y}" x2="{X(c):.1f}" y2="{y}" stroke="var(--ink-2)" stroke-width="1.4" stroke-dasharray="{"3 3" if proto else "0"}"/>')
            b.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="5" class="fsurf" stroke="var(--s2)" stroke-width="2">{tip(tt)}</circle>')
            b.append(f'<circle cx="{X(c):.1f}" cy="{y}" r="5.5" class="f1" stroke="var(--surface)" stroke-width="1.5">{tip(tt)}</circle>')
            right = max(X(a), X(c))
            b.append(T(right + 10, y + 4, f"{a} &rarr; {c}" if a != c else f"{a}", "ink2", 10))
            y += rowh
    b.append(T(lab_w + pw + gap / 2, H - 6, "pairs recovered; shaded: at or above the bar; mass-action axis starts at 35", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "Candidate controls under the earlier rule and under V5lex", TITLES["fig05"], LEGENDS["fig05"])


def fig_early_error():
    P = D["early_pilot"]
    rows = [("control", "1601-time reference: M = 1601 on [0, stop], N = 10"),
            ("m51-n80", "early window m51-n80: first 51 times, N = 80"),
            ("m101-n40", "early window m101-n40: first 101 times, N = 40"),
            ("m201-n20", "early window m201-n20: first 201 times, N = 20 (not fitted)"),
            ("m101-n10-d1", "full window m101-n10-d1: 101 times on [0, stop], N = 10"),
            ("perturb-c m201", "reference axis m201: 201 times on [0, stop], N = 10")]
    W, x0, x1, lo, hi = 1000, 380, 960, -5, -1
    X = lambda v: x0 + (x1 - x0) * (math.log10(v) - lo) / (hi - lo)
    rowh = 30
    H = 34 + len(rows) * rowh + 46
    b = []
    for k in range(lo, hi + 1):
        b.append(f'<line x1="{X(10 ** k):.1f}" y1="22" x2="{X(10 ** k):.1f}" y2="{H - 46}" class="gl"/>')
        b.append(T(X(10 ** k), H - 30, f"1e{k}", "mut", 10.5, "middle"))
    y = 40
    for key, lab in rows:
        s = P[key]
        b.append(T(12, y + 4, E(lab), "ink2", 11.5))
        b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="var(--rule)" stroke-width="1"/>')
        for cls, fc, dy in (("mass_action", "f1", 0), ("saturating", "f2", 0)):
            v = s[cls]["median_e"]
            t = f"{lab}: {cls} median e {v:.3g}; ratio to control {s[cls]['median_e_over_e_control']:.3g}"
            if cls == "mass_action":
                b.append(f'<circle cx="{X(v):.1f}" cy="{y + dy}" r="5.5" class="{fc}" stroke="var(--surface)" stroke-width="2">{tip(t)}</circle>')
            else:
                b.append(f'<rect x="{X(v) - 5:.1f}" y="{y - 5}" width="10" height="10" class="{fc}" stroke="var(--surface)" stroke-width="2">{tip(t)}</rect>')
        y += rowh
    b.append(T((x0 + x1) / 2, H - 10, "median relative target error e over the pairs of the class (log scale)", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "Target error of the early-window candidates against the 1601-time reference and full-window grids",
               TITLES["fig03"], LEGENDS["fig03"])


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
    band_lo, band_hi = 1 - max(r["v5"]["overall"] for r in D["reps"]["rows"]) / CTL, 1 - min(r["v5"]["overall"] for r in D["reps"]["rows"]) / CTL
    b.append(f'<rect x="{ox + 26}" y="{Y(band_hi):.1f}" width="{pw - 36}" height="{max(Y(band_lo) - Y(band_hi), 1.5):.1f}" fill="var(--accent)" opacity="0.22">'
             f'{tip(f"control replicate range: counts 97 to 100, loss {band_lo:.3f} to {band_hi:.3f}")}</rect>')
    for t in [0, 0.25, 0.5, 0.75, 1]:
        b.append(f'<line x1="{ox + 26}" y1="{Y(t):.1f}" x2="{ox + pw - 10}" y2="{Y(t):.1f}" class="{"ref" if t == 0.75 else "gl"}"/>')
        b.append(T(ox + 22, Y(t) + 4, f"{t:g}", "mut", 10, "end"))
    # earlier rule beside (derived loss against the control's earlier-rule count)
    pts_er = [(X(0), Y(0))] + [(X(i + 1), Y(1 - L["pc_form"]["overall"] / CTL_ER)) for i, L in enumerate(lv)]
    b.append('<polyline class="ln st2" stroke-width="1.3" stroke-dasharray="2 3" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_er) + '"/>')
    for i, L in enumerate(lv):
        x, y = pts_er[i + 1]
        tt = f'{L["name"]}: earlier rule beside {L["pc_form"]["overall"]} of 111, derived loss 1 - {L["pc_form"]["overall"]}/{CTL_ER} = {1 - L["pc_form"]["overall"] / CTL_ER:.3f}'
        b.append(f'<path d="M{x:.1f},{y - 4.5:.1f} L{x + 4.5:.1f},{y + 3.5:.1f} L{x - 4.5:.1f},{y + 3.5:.1f} Z" class="fsurf" stroke="var(--s2)" stroke-width="1.5">{tip(tt)}</path>')
    pts = [(X(0), Y(0))] + [(X(i + 1), Y(L["loss"])) for i, L in enumerate(lv)]
    b.append('<polyline class="ln st1" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
    b.append(f'<circle cx="{X(0):.1f}" cy="{Y(0):.1f}" r="4.5" class="fsurf" stroke="var(--ink-2)" stroke-width="1.5">{tip("control m101-n40: loss 0 by definition (97 of 111 under V5lex)")}</circle>')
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
    W, x0, x1, lo, hi = 1000, 300, 900, 60, 104
    X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
    rowh, grp = 17, 26
    reps = [r["v5"]["overall"] for r in D["reps"]["rows"]]
    nrows = 3 + sum(len(D["axes"][a]["levels"]) for a, _ in axes)
    H = 20 + nrows * rowh + (len(axes) + 1) * grp + 40
    b = []
    b.append(f'<rect x="{X(min(reps)):.1f}" y="14" width="{X(max(reps)) - X(min(reps)):.1f}" height="{H - 52}" fill="var(--accent)" opacity="0.16"/>')
    for v in range(lo, hi + 1, 5):
        b.append(f'<line x1="{X(v):.1f}" y1="14" x2="{X(v):.1f}" y2="{H - 38}" class="gl"/>')
        b.append(T(X(v), H - 24, str(v), "mut", 10.5, "middle"))
    y = 20
    b.append(T(12, y + 10, "control m101-n40, variance replicates", "ink", 12, weight=600))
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
    b.append(T((x0 + x1) / 2, H - 6, "pairs recovered under V5lex, of 111 (axis starts at 60); shaded: control replicate range 97 to 100", "mut", 10.5, "middle"))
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
    ce = [r for r in D["early"] if r["config"] == "m101-n40"][0]["median_e"]
    b.append(f'<line x1="{X(ce):.1f}" y1="{y1}" x2="{X(ce):.1f}" y2="{y0}" stroke="var(--accent)" stroke-width="1.5"/>')
    b.append(T(X(ce) + 4, y1 + 10, f"control median e {sci_t(ce)}", "ink2", 10.5))
    for ax in AX:
        sq = ax in ("m", "noise", "estimator")
        for L in D["axes"][ax]["levels"]:
            e = L["median_e"]
            t = f'{ax} {L["name"]}: median e {e:.3g}, loss {L["loss"]:.3f} ({L["pooled"]["overall"]} of 111)'
            if sq:
                b.append(f'<rect x="{X(e) - 4:.1f}" y="{Y(L["loss"]) - 4:.1f}" width="8" height="8" class="f2" opacity="0.9">{tip(t)}</rect>')
            else:
                b.append(f'<circle cx="{X(e):.1f}" cy="{Y(L["loss"]):.1f}" r="4.2" class="f1" opacity="0.9">{tip(t)}</circle>')
    b.append(T((x0 + x1) / 2, H - 6, "median relative target error e of the level over its 111 pairs (log scale)", "mut", 10.5, "middle"))
    b.append(T(14, (y0 + y1) / 2, "loss", "mut", 10.5, "middle", extra=f'transform="rotate(-90 14 {(y0 + y1) / 2})"'))
    return svg(W, H, "".join(b), "Loss against median target error across all 44 levels", TITLES["fig07"], LEGENDS["fig07"])


def fig_lost_classes():
    lv = D["lost_classes"]
    W = 1000
    lab_w, pw, gap = 190, 350, 40
    top = 60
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
    b.append(T(W / 2, H - 6, "lost pairs at the level: recovered at the control m101-n40 under V5lex and not at the level", "mut", 10.5, "middle"))
    return svg(W, H, "".join(b), "V5lex classes of lost pairs by kinetic class", TITLES["fig09"], LEGENDS["fig09"])


FIGS = [
    ("fig01", "fig01_recovery_reference_points.svg", fig_reference),
    ("fig02", "fig02_full_window_screen_counts.svg", fig_screen),
    ("fig03", "fig03_early_window_target_error.svg", fig_early_error),
    ("fig04", "fig04_weak_form_gate.svg", fig_weak_gate),
    ("fig05", "fig05_candidate_controls.svg", fig_cands),
    ("fig06", "fig06_axis_loss_by_level.svg", fig_loss),
    ("fig07", "fig07_loss_vs_target_error.svg", fig_loss_e),
    ("fig08", "fig08_level_counts_vs_replicates.svg", fig_band),
    ("fig09", "fig09_lost_pair_classes.svg", fig_lost_classes),
]


def main():
    global ROOT, D, CTL_ER
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(here.parent), help="archive (or original project) root; default: parent of figures/")
    ap.add_argument("--out", default=None, help="output directory; default: <root>/figures/out")
    ap.add_argument("--list-inputs", action="store_true", help="print the data files each figure reads")
    a = ap.parse_args()
    ROOT = Path(a.root).resolve()
    out = Path(a.out).resolve() if a.out else ROOT / "figures/out"
    D = collect()
    CTL_ER = D["axis_control_er"]["overall"]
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
