"""Draw matplotlib versions of report figures 6, 9 and 10 + 12, and the clot-study donor figure,
from the archived data.

Figures (key: output stem; the first three adapted from the SVG in figures/out/)

  fig06     fig06_axis_recovery_by_level         from fig06_axis_loss_by_level.svg. Fraction of
            (sample, equation) pairs recovered under V5lex at each level of the six perturbation
            axes relative to the control fd8-m201, in place of the loss 1 - count / 97.
  fig09     fig09_lost_pair_classes              from fig09_lost_pair_classes.svg. Lost pairs at the
            12 reported and comparison levels, split into data-limited (D) and search-limited (S).
  fig10_12  fig10_12_case1023_states_and_rates   fig10_case1023_states.svg (panels a-d) and
            fig12_case1023_percapita_rates.svg (panels e, f) combined into one figure.
  clot      clot_donor_fits                      hypotheses/clot: each donor's TEG record, the published
            model, and the candidate structure(s) with coefficients refitted to that donor.

Usage, from the archive root (uv builds .venv from pyproject.toml and uv.lock on first use):

  uv run figures/mpl/make_figures.py                       # all figures, PNG + SVG, 7 in wide, 300 dpi
  uv run figures/mpl/make_figures.py --only fig06 --dpi 600
  uv run figures/mpl/make_figures.py --width 5             # height follows each figure's aspect ratio
  uv run figures/mpl/make_figures.py --height 6 --formats svg
  uv run figures/mpl/make_figures.py --list                # keys, stems, aspect ratios, input files

Outputs go to figures/mpl/out/ unless --out is given.

Where to tweak

  Section 1, THEME     Colours (PALETTE), fonts (FONT), line and marker sizes (LINE). Every figure
                       reads these values, so one change applies to all figures.
  Section 1, SERIES    Colour and line style of each named series (deposited model, A1, A2, A3,
                       stored data). Every panel that draws a series uses this entry.
  Section 4            One draw_* function per figure. Each starts with a block of constants
                       (axis limits, ticks, label positions) for that figure only.
  Section 5, FIGURES   Output file stem and aspect ratio (height / width) of each figure.

Size: give --width or --height in inches; the other side follows the figure's aspect ratio. The
default width is 7 in. Font sizes are in points and stay fixed when the figure size changes, so at
widths well below 7 in reduce the sizes in FONT. --dpi sets the resolution of the PNG files; SVG
output is vector graphics.

Data: every plotted number is read from the archived run files under --root (default: the archive
root, two directories above this file). Nothing is fitted, scored or classified here. --list prints
the files each figure reads.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cycler import cycler  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# =============================================================================================
# 1. THEME: colours, fonts, line widths. All figures read these values.
# =============================================================================================

# Colours. The values are the light-theme colours of the report style sheet, so the figures match
# the report figures in figures/out/. s1 to s4 are the categorical series colours; assign them in
# this order (s1 first) so that a series keeps its colour across figures.
PALETTE = {
    "background": "#ffffff",  # figure and axes background
    "ink": "#111414",         # panel titles
    "ink_2": "#4c524f",       # tick labels, annotations, reference lines
    "muted": "#7c837f",       # axis labels and secondary notes
    "grid": "#e1e4e0",        # grid lines
    "axis": "#c4ccc6",        # spines and tick marks
    "accent": "#0f5f6b",      # control references: replicate band, reported-level ring, N range
    "s1": "#0021a5",          # blue
    "s2": "#fa4616",          # orange
    "s3": "#22884c",          # green
    "s4": "#f2a900",          # yellow
}

# Fonts. matplotlib uses the first family in the list that is installed and falls back to the next
# one for glyphs the first lacks. DejaVu Sans ships with matplotlib, so it is always available.
FONT = {
    "family": ["Helvetica", "Arial", "DejaVu Sans"],
    "size": 8,           # default text size (pt): annotations, legend
    "title_size": 8.5,   # panel titles (pt)
    "label_size": 8,     # axis labels (pt)
    "tick_size": 7,      # tick labels (pt)
    "note_size": 7,      # small notes inside panels (pt)
}

# Lines and markers (widths in pt, marker sizes in pt).
LINE = {
    "width": 1.5,            # data lines
    "thin": 0.6,             # many overlaid lines (replicate trajectories)
    "reference": 0.8,        # dashed reference lines (thresholds, K values)
    "axis": 0.8,             # spines and tick marks
    "grid": 0.6,
    "marker": 4.5,           # data markers
    "ring": 10,              # ring around the reported level (fig06)
    "marker_edge": 1.2,
    "band_alpha": 0.18,      # translucent bands (replicate range, observed range)
}

# Panel letters (a, b, c, ...) in front of panel titles. False removes them.
PANEL_LETTERS = True

# SVG text: "path" draws glyphs as outlines, so the SVG looks the same on every machine; "none"
# keeps text as editable <text> elements, rendered with the viewer's installed fonts.
SVG_FONTTYPE = "path"

# Named series shared across panels. Keys are the Line2D keyword arguments (color, linestyle, ...).
# Dash patterns are (offset, (on, off, ...)) in units of the line width.
SERIES = {
    "deposited": {"color": PALETTE["s1"], "linestyle": "-"},
    "A1": {"color": PALETTE["s2"], "linestyle": (0, (4, 2.5))},
    "A2": {"color": PALETTE["s3"], "linestyle": (0, (1, 1.6))},
    "A3": {"color": PALETTE["s4"], "linestyle": (0, (6, 2, 1.5, 2))},
    "stored_data": {"color": PALETTE["ink_2"]},
    "published": {"color": PALETTE["s1"], "linestyle": "-"},              # clot: published model
    "candidate": {"color": PALETTE["s2"], "linestyle": (0, (4, 2.5))},    # clot: candidates, in order
    "candidate_2": {"color": PALETTE["s3"], "linestyle": (0, (1, 1.6))},
    "candidate_3": {"color": PALETTE["s4"], "linestyle": (0, (6, 2, 1.5, 2))},
    "v5lex": {"color": PALETTE["s1"]},
    "data_limited": {"color": PALETTE["s1"]},
    "search_limited": {"color": PALETTE["s2"]},
}


def apply_theme() -> None:
    """Set matplotlib defaults from PALETTE, FONT and LINE. Called once before any figure is drawn."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT["family"],
        "font.size": FONT["size"],
        "text.color": PALETTE["ink_2"],
        "mathtext.default": "regular",  # math text ($2^{-4}$) in the same font as plain text
        "axes.facecolor": PALETTE["background"],
        "axes.edgecolor": PALETTE["axis"],
        "axes.linewidth": LINE["axis"],
        "axes.titlesize": FONT["title_size"],
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlepad": 5,
        "axes.labelsize": FONT["label_size"],
        "axes.labelcolor": PALETTE["muted"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=[PALETTE[k] for k in ("s1", "s2", "s3", "s4")]),
        "grid.color": PALETTE["grid"],
        "grid.linewidth": LINE["grid"],
        "xtick.color": PALETTE["axis"],
        "ytick.color": PALETTE["axis"],
        "xtick.labelcolor": PALETTE["ink_2"],
        "ytick.labelcolor": PALETTE["ink_2"],
        "xtick.labelsize": FONT["tick_size"],
        "ytick.labelsize": FONT["tick_size"],
        "xtick.major.width": LINE["axis"],
        "ytick.major.width": LINE["axis"],
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": LINE["width"],
        "lines.markersize": LINE["marker"],
        "legend.frameon": False,
        "legend.fontsize": FONT["size"],
        "legend.handlelength": 2.4,
        "legend.columnspacing": 1.6,
        "figure.facecolor": PALETTE["background"],
        "savefig.facecolor": PALETTE["background"],
        "figure.constrained_layout.h_pad": 0.04,
        "figure.constrained_layout.w_pad": 0.04,
        "svg.fonttype": SVG_FONTTYPE,
        "svg.hashsalt": "res-2026-sr-biomodels",  # fixed element ids: identical SVG on every run
    })


# =============================================================================================
# 2. DATA: read the archived run files. Each loader returns plain dicts and lists.
# =============================================================================================

AXES = ("n", "p", "m", "noise", "window", "estimator")  # the six perturbation axes, figure order
AXIS_NAME = {"n": "Replicate count", "p": "Initial-condition amplitude", "m": "Measurement-time count",
             "noise": "Measurement noise", "window": "Observation window", "estimator": "Estimator step"}
AXIS_SYMBOL = {"n": "N", "p": "d", "m": "M", "noise": r"$\sigma$", "window": "d", "estimator": "q"}
AXIS_VARIABLE = {  # x-axis label of each axis panel (fig06)
    "n": "N (replicates per model)",
    "p": "d (amplitude P = 25/d per cent)",
    "m": "M (times on [0, stop])",
    "noise": r"$\sigma$ (relative state noise)",
    "window": "d (window [0, stop / d])",
    "estimator": r"q (stencil spacing q $\cdot$ stop / 200)",
}

CONTROL_ID = "fd8-m201"  # adopted control of the full-window study (runs/perturb-e/control/adopted.json)
AXIS_SUMMARY = "runs/perturb-e/axes/{axis}/summary.json"
REPLICATES = "runs/perturb-e/control/fd8-m201/reps/summary.json"
LOST_CLASSES = "runs/perturb-e/axes/gap/class_counts.json"
CASE_1023 = "hypotheses/cancer/data/case_1023.json"
UNRECOVERED = "hypotheses/cancer/data/unrecovered.json"
LITERATURE = "hypotheses/cancer/data/literature.json"
CLOT_FITS = "hypotheses/clot/data/donor_fits.json"


def read_json(root: Path, rel: str) -> dict:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"input file missing under {root}: {rel}")
    return json.loads(path.read_text())


def load_axes(root: Path) -> dict:
    """Pooled V5lex counts of every axis level, the control count, and the control replicates.

    Returns {"n_pairs": 111, "replicates": [97, 98, 95],
             "axes": {axis: {"control_count", "reported", "comparison",
                             "levels": [{"name", "value", "count"}, ...]}}}
    with levels ordered mildest to most severe.
    """
    reps = read_json(root, REPLICATES)
    out = {"replicates": [r["v5lex"]["pooled"]["overall"] for r in reps["rows"]], "axes": {}}
    n_pairs = set()
    for axis in AXES:
        s = read_json(root, AXIS_SUMMARY.format(axis=axis))
        ctl = s["control"]["pooled"]["overall"]
        levels = []
        for name in s["decision"]["order_mildest_to_most_severe"]:
            lv = s["levels"][name]
            count = lv["pooled"]["overall"]
            # The stored loss is 1 - count / control count; this check confirms the counts read here.
            assert abs(lv["loss"] - (1 - count / ctl)) < 1e-9, (axis, name)
            n_pairs.add(lv["n_pairs"])
            levels.append({"name": name, "value": lv["value"], "count": count})
        assert s["control"]["config_id"] == CONTROL_ID, (axis, s["control"]["config_id"])
        out["axes"][axis] = {"control_count": ctl, "reported": s["reported_level"],
                             "comparison": s["comparison_level"], "levels": levels}
    assert len(n_pairs) == 1, n_pairs
    out["n_pairs"] = n_pairs.pop()
    # The reported control run is replicate m = 0.
    assert out["replicates"][0] == out["axes"]["n"]["control_count"]
    return out


def load_lost_classes(root: Path) -> dict:
    """Lost-pair class counts at the reported and comparison levels.

    Returns {"rows": [{"axis", "level", "value", "role",
                       "mass_action": {"D", "S", "n"}, "saturating": {...}}, ...]}
    in the order of class_counts.json (per axis: reported level, then comparison level).
    """
    cc = read_json(root, LOST_CLASSES)
    values = {axis: {n: lv["value"] for n, lv in read_json(root, AXIS_SUMMARY.format(axis=axis))["levels"].items()}
              for axis in AXES}
    rows = []
    for lv in cc["levels"]:
        row = {"axis": lv["axis"], "level": lv["level"], "value": values[lv["axis"]][lv["level"]], "role": lv["role"]}
        for cls in ("mass_action", "saturating"):
            c = lv["class_counts"][cls]
            # Only D and S occur at these levels; a non-zero F, O or R count would need its own bar.
            assert c["D"] + c["S"] == c["n"], (lv["axis"], lv["level"], cls, c)
            row[cls] = {"D": c["D"], "S": c["S"], "n": c["n"]}
        rows.append(row)
    return {"rows": rows}


def _terms(terms: list[dict]) -> dict:
    """{(part, monomial): coefficient} from a stored list of expression terms."""
    return {(t["part"], t["monomial"]): t["coefficient"] for t in terms}


def load_case1023(root: Path) -> dict:
    """Case BIOMD0000001023, normal-cell equation N: states, simulations and per-capita rates.

    States (panels a-d): sample s80008, 40 replicates; X holds the stored states at the 100
    retained times t_window[1:], the simulations run on all 101 times of t_window.
    Rates (panels e, f), all as functions of N:
      deposited  dN/dt = r N - b N^2 - gamma N T - eta N I            (deposited_terms)
      A1         dN/dt = (p3 N + p1 N T + p2 N I) / (N + K)           (returned for s80008)
      A2         dN/dt = r N - b N^2 - g N T + c N^2 T - e N I        (returned for s80007)
      A3         per-capita (r - c N) / (1 + N/K), loss g / (1 + N/K) (literature.json "A3")
    """
    case = read_json(root, CASE_1023)
    unrec = read_json(root, UNRECOVERED)
    lit = read_json(root, LITERATURE)
    pairs = {p["pool"]: p for p in unrec["pairs"] if p["model_id"] == "BIOMD0000001023"}
    s = case["samples"]["s80008"]

    X = np.array(s["X"])                             # (replicate, retained time, species)
    dep_sim = np.array(s["sim_window"]["deposited"])  # (replicate, time, species)
    a1_sim = np.array(s["sim_window"]["alternative"])
    # Integration error carried by the stored N: largest |stored - re-integrated deposited|.
    integration_error = float(np.max(np.abs(dep_sim[:, 1:, 0] - X[..., 0])))
    n_all = np.concatenate([np.array(case["samples"][k]["X"])[..., 0].ravel() for k in case["samples"]])

    dep = _terms(pairs["s80007"]["deposited_terms"])
    a1 = _terms(pairs["s80008"]["selected"]["terms"])
    K1 = a1[("denominator", "1")]
    a2 = {}
    for pool in ("s80007", "s80009"):
        c = _terms(pairs[pool]["selected"]["terms"])
        a2[pool] = {"r": c[("numerator", "Normal_cells")], "b": -c[("numerator", "Normal_cells**2")],
                    "g": -c[("numerator", "Normal_cells*Tumor_cells")],
                    "c": c[("numerator", "Normal_cells**2*Tumor_cells")]}
    a2_spread = max(abs(a2["s80009"][k] / a2["s80007"][k] - 1) for k in a2["s80007"])

    return {
        "species": case["species"],
        "t": np.array(case["t_window"]),
        "X": X, "dep_sim": dep_sim, "a1_sim": a1_sim,
        "integration_error": integration_error,
        "n_range": (float(n_all.min()), float(n_all.max())),
        "deposited": {"r": dep[("numerator", "Normal_cells")], "b": -dep[("numerator", "Normal_cells**2")],
                      "gamma": -dep[("numerator", "Normal_cells*Tumor_cells")]},
        "A1": {"r": a1[("numerator", "Normal_cells")] / K1, "g": -a1[("numerator", "Normal_cells*Tumor_cells")] / K1,
               "K": K1},
        "A2": dict(a2["s80007"], KT=a2["s80007"]["g"] / a2["s80007"]["c"]),
        "A2_s80009_max_rel_diff": a2_spread,
        "A3": lit["A3"],
    }


def load_clot(root: Path) -> dict:
    """Clot study, ten donors: measured TEG amplitude, the published model, and the candidate
    structures refitted to each donor (hypotheses/clot/scripts/summarize.py).

    Returns {"t": (179,), "candidates": [{"id", "name", "class", "N"}, ...],
             "donors": [{"donor", "y", "published": {"y", "r2", "k1", "k2", "k3"},
                         "candidates": {id: {"y", "r2", "c"}}}, ...]}
    """
    d = read_json(root, CLOT_FITS)
    donors = []
    for row in d["donors"]:
        donors.append({"donor": row["donor"], "y": np.array(row["y"]),
                       "published": {**row["published"], "y": np.array(row["published"]["y"])},
                       "candidates": {k: {**v, "y": np.array(v["y"])} for k, v in row["candidates"].items()}})
    return {"t": np.array(d["t"]), "candidates": d["candidates"], "donors": donors}


# =============================================================================================
# 3. HELPERS shared by the figure functions
# =============================================================================================

def panel_title(ax, letter: str, text: str) -> None:
    """Bold left-aligned panel title, with the panel letter in front when PANEL_LETTERS is True."""
    ax.set_title(f"{letter}   {text}" if PANEL_LETTERS else text)


def level_text(axis: str, value: float, symbol: bool = False) -> str:
    """Tick text of an axis level: noise sigma as a power of 2, other axes as the plain value.

    symbol=True prefixes the axis symbol, e.g. "N = 1" or "sigma = 2^-4"."""
    if axis == "noise":
        core = rf"$2^{{{-int(round(-math.log2(value)))}}}$"
    else:
        core = f"{value:g}"
    return f"{AXIS_SYMBOL[axis]} = {core}" if symbol else core


_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci(x: float, digits: int = 1) -> str:
    """x in scientific notation with Unicode superscripts, e.g. "8.5 × 10⁻⁵" (plain text, no mathtext)."""
    mant, exp = f"{x:.{digits}e}".split("e")
    return f"{mant} × 10{str(int(exp)).translate(_SUPERSCRIPT)}"


def legend_below(fig: Figure, handles: list, ncols: int) -> None:
    """Figure legend centred below all panels (constrained layout leaves room for it)."""
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols)


def series_line(name: str, label: str, **kw) -> Line2D:
    """Legend handle for a named SERIES entry drawn as a line."""
    return Line2D([], [], **{**SERIES[name], "linewidth": LINE["width"], **kw}, label=label)


# =============================================================================================
# 4. FIGURES: one draw function per figure. Each takes the Figure and the loader's output.
# =============================================================================================

# fig06: what the y axis shows.
#   "pairs":   count / 111, the fraction of all (sample, equation) pairs recovered.
#   "control": count / control count (97), i.e. 1 - loss, the complement of the original figure.
FIG06_FRACTION_OF = "pairs"


def draw_fig06(fig: Figure, d: dict) -> None:
    """Fraction recovered against level, six axes in a 2 x 3 grid (adapted from figure 6).

    Each panel: the control fd8-m201 at "ctl" (hollow), then the levels mildest to most severe.
    The band is the control's replicate range (95 to 98 counts). The dashed line is the reporting
    threshold, a count of 0.25 x the control count (loss 0.75): the reported level (ring) is the
    mildest level at or below it, the comparison level (square) the next milder one.
    """
    # ---- constants for this figure -----------------------------------------------------------
    report_loss = 0.75                   # loss at which a level is reported (study design)
    ylim = (-0.03, 1.06)
    yticks = [0, 0.25, 0.5, 0.75, 1.0]
    ylabel = {"pairs": f"fraction of the {d['n_pairs']} pairs recovered",
              "control": "count / control count"}[FIG06_FRACTION_OF]
    # ------------------------------------------------------------------------------------------
    axs = fig.subplots(2, 3, sharey=True)
    reps = d["replicates"]
    for i, (ax, axis) in enumerate(zip(axs.flat, AXES)):
        A = d["axes"][axis]
        ctl = A["control_count"]
        denom = d["n_pairs"] if FIG06_FRACTION_OF == "pairs" else ctl
        counts = np.array([ctl] + [lv["count"] for lv in A["levels"]])
        x = np.arange(len(counts))
        y = counts / denom

        ax.axhspan(min(reps) / denom, max(reps) / denom, color=PALETTE["accent"], alpha=LINE["band_alpha"],
                   linewidth=0, zorder=0)
        ax.axhline((1 - report_loss) * ctl / denom, color=PALETTE["ink_2"], linewidth=LINE["reference"],
                   linestyle=(0, (4, 3)), zorder=1)
        ax.plot(x, y, marker="o", markeredgewidth=0, zorder=3, **SERIES["v5lex"])
        ax.plot(x[0], y[0], marker="o", color=PALETTE["background"], markeredgecolor=PALETTE["ink_2"],
                markeredgewidth=LINE["marker_edge"], zorder=4)
        for j, lv in enumerate(A["levels"], start=1):
            if lv["name"] == A["reported"]:
                ax.plot(x[j], y[j], marker="o", markersize=LINE["ring"], markerfacecolor="none",
                        markeredgecolor=PALETTE["accent"], markeredgewidth=LINE["marker_edge"] + 0.3, zorder=5)
            if lv["name"] == A["comparison"]:
                ax.plot(x[j], y[j], marker="s", markersize=LINE["ring"] - 1, markerfacecolor="none",
                        markeredgecolor=PALETTE["ink_2"], markeredgewidth=LINE["marker_edge"], zorder=5)

        ax.set_xticks(x, ["ctl"] + [level_text(axis, lv["value"]) for lv in A["levels"]])
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel(AXIS_VARIABLE[axis])
        panel_title(ax, "abcdef"[i], AXIS_NAME[axis])
    for ax in axs[:, 0]:
        ax.set_ylabel(ylabel)

    legend_below(fig, [
        Line2D([], [], marker="o", markeredgewidth=0, label="V5lex, level", **SERIES["v5lex"]),
        Line2D([], [], marker="o", linestyle="none", color=PALETTE["background"], markeredgecolor=PALETTE["ink_2"],
               markeredgewidth=LINE["marker_edge"], label=f"control {CONTROL_ID} (ctl)"),
        Patch(facecolor=PALETTE["accent"], alpha=LINE["band_alpha"], label=f"control replicate range ({min(reps)} to {max(reps)})"),
        Line2D([], [], marker="o", linestyle="none", markersize=LINE["ring"] * 0.8, markerfacecolor="none",
               markeredgecolor=PALETTE["accent"], markeredgewidth=LINE["marker_edge"] + 0.3, label="reported level"),
        Line2D([], [], marker="s", linestyle="none", markersize=LINE["ring"] * 0.7, markerfacecolor="none",
               markeredgecolor=PALETTE["ink_2"], markeredgewidth=LINE["marker_edge"], label="comparison level"),
        Line2D([], [], color=PALETTE["ink_2"], linewidth=LINE["reference"], linestyle=(0, (4, 3)),
               label=f"0.25 × control count (loss {report_loss})"),
        # direction of the level axis, shown once here instead of in every x label
        Line2D([], [], marker=r"$\rightarrow$", markersize=9, linestyle="none", color=PALETTE["ink_2"],
               label="levels left to right: mildest to most severe"),
    ], ncols=3)


def draw_fig09(fig: Figure, d: dict) -> None:
    """Lost pairs by V5lex class at the 12 reported and comparison levels (adapted from figure 9).

    Two panels (mass action, saturating) on a shared count axis. Rows are grouped by axis under a
    bold axis name; each bar is split into data-limited (D) and search-limited (S) pairs.
    """
    # ---- constants for this figure -----------------------------------------------------------
    bar_height = 0.72
    group_gap = 0.5            # extra space (in rows) between axis groups
    xmax = 70                  # count axis upper limit (largest bar: 53 pairs)
    xticks = range(0, 61, 10)
    role_text = {"reported": "reported", "comparison": "comparison"}
    # ------------------------------------------------------------------------------------------
    # y positions: one header row per axis group, then one row per level.
    ypos, ylabels, headers = [], [], []
    y = 0.0
    last_axis = None
    for row in d["rows"]:
        if row["axis"] != last_axis:
            if last_axis is not None:
                y += group_gap
            headers.append(len(ylabels))
            ylabels.append(AXIS_NAME[row["axis"]])
            ypos.append(y)
            y += 1
            last_axis = row["axis"]
        ylabels.append(f"{level_text(row['axis'], row['value'], symbol=True)}, {role_text[row['role']]}")
        ypos.append(y)
        y += 1
    bar_y = [p for k, p in enumerate(ypos) if k not in headers]

    axs = fig.subplots(1, 2, sharey=True, sharex=True)
    for ax, (cls, title) in zip(axs, (("mass_action", "Mass-action"), ("saturating", "Saturating"))):
        D = np.array([r[cls]["D"] for r in d["rows"]])
        S = np.array([r[cls]["S"] for r in d["rows"]])
        # A thin background-coloured edge leaves a gap between the D and S segments.
        ax.barh(bar_y, D, height=bar_height, color=SERIES["data_limited"]["color"],
                edgecolor=PALETTE["background"], linewidth=0.8)
        ax.barh(bar_y, S, left=D, height=bar_height, color=SERIES["search_limited"]["color"],
                edgecolor=PALETTE["background"], linewidth=0.8)
        for yy, dv, sv in zip(bar_y, D, S):
            ax.text(dv + sv + 1, yy, f"{dv} D · {sv} S" if dv + sv else "0",
                    va="center", fontsize=FONT["note_size"], color=PALETTE["ink_2"])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlim(0, xmax)
        ax.set_xticks(list(xticks))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"lost relative to the control {CONTROL_ID}")
        ax.set_title(title)
    axs[0].set_yticks(ypos, ylabels)
    axs[0].invert_yaxis()  # first row at the top (shared y axis: applies to both panels)
    for k in headers:
        lab = axs[0].get_yticklabels()[k]
        lab.set_fontweight("bold")
        lab.set_color(PALETTE["ink"])

    # Lost pair: recovered under V5lex at the control, not recovered at the level.
    legend_below(fig, [Patch(color=SERIES["data_limited"]["color"], label="D, data-limited"),
                       Patch(color=SERIES["search_limited"]["color"], label="S, search-limited")], ncols=2)


def draw_fig10_12(fig: Figure, d: dict) -> None:
    """Case BIOMD0000001023, normal-cell equation N (figures 10 and 12 combined).

    a-c  stored states N, T, I of sample s80008 (40 replicates, every 5th retained time), with the
         deposited model and the model with the N equation replaced by A1, simulated from the same
         initial conditions.
    d    N under A1 minus N under the deposited model, against the integration-error band of the
         stored N.
    e    per-capita proliferation of N with T = I = 0, for the deposited equation and A1 to A3.
    f    tumor-induced loss of N per normal cell per unit T, same equations.
    e, f: the shaded band is the range of N observed in the three samples.
    """
    # ---- constants for this figure -----------------------------------------------------------
    t_ticks = [0, 0.5, 1, 1.5, 1.875]
    state_ylim = {"Normal_cells": (0, 1.4), "Tumor_cells": (0.6, 2.8), "Immune_cells": (0.6, 1.6)}
    state_title = {"Normal_cells": "Normal cells N", "Tumor_cells": "Tumor cells T", "Immune_cells": "Immune cells I"}
    data_every = 5               # plot every 5th retained time of the stored data
    diff_scale = 1e5             # panel d is drawn in units of 1e-5
    diff_ylim = (-4, 10)
    n_grid = np.logspace(-2, 6, 400)   # N values for panels e and f
    rate_xlim = (1e-2, 1e6)
    prolif_ylim = (-0.5, 0.5)
    loss_ylim = (-0.5, 1.0)
    # direct labels: (x, y, horizontal alignment) in data coordinates
    prolif_labels = {"deposited": (3e4, 0.46, "center"), "A1": (1.5e4, 0.06, "left"),
                     "A2": (560, -0.42, "right"), "A3": (2500, -0.25, "left")}
    loss_labels = {"deposited": (3e4, 0.86, "center"), "A1": (1.4e4, 0.16, "left"),
                   "A2": (1000, -0.2, "right"), "A3": (300, 0.62, "right")}
    # ------------------------------------------------------------------------------------------
    axd = fig.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "f"]])
    t, X = d["t"], d["X"]
    thin = {"linewidth": LINE["thin"]}

    # a-c: states
    for letter, k, sp in zip("abc", range(3), d["species"]):
        ax = axd[letter]
        ax.plot(t, d["dep_sim"][:, :, k].T, alpha=0.5, **SERIES["deposited"], **thin)
        ax.plot(t, d["a1_sim"][:, :, k].T, alpha=0.8, **SERIES["A1"], **thin)
        j = np.arange(data_every - 1, X.shape[1], data_every)   # retained-time index; X[:, j] is at t[j + 1]
        ax.scatter(np.broadcast_to(t[j + 1], (X.shape[0], j.size)), X[:, j, k], s=2.5, linewidths=0,
                   alpha=0.55, zorder=3, **SERIES["stored_data"])
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(*state_ylim[sp])
        ax.set_xticks(t_ticks, [f"{v:g}" for v in t_ticks])
        ax.set_xlabel("time (days)")
        ax.set_ylabel("relative concentration")
        panel_title(ax, letter, state_title[sp])

    # d: A1 minus deposited, N
    ax = axd["d"]
    err = d["integration_error"] * diff_scale
    ax.axhspan(-err, err, color=PALETTE["ink_2"], alpha=0.12, linewidth=0, zorder=0)
    ax.plot(t, (d["a1_sim"][:, :, 0] - d["dep_sim"][:, :, 0]).T * diff_scale, alpha=0.6,
            **{**SERIES["A1"], "linestyle": "-"}, **thin)
    max_diff = float(np.max(np.abs(d["a1_sim"][..., 0] - d["dep_sim"][..., 0])))
    ax.text(0.03, 0.95, f"largest difference {sci(max_diff)}, with N up to {X[..., 0].max():.2f}",
            transform=ax.transAxes, va="top", fontsize=FONT["note_size"])
    ax.text(t[-1] * 0.99, -err - 0.4, f"±{sci(d['integration_error'])}: integration error of stored N",
            ha="right", va="top", fontsize=FONT["note_size"], color=PALETTE["muted"])
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*diff_ylim)
    ax.set_xticks(t_ticks, [f"{v:g}" for v in t_ticks])
    ax.set_xlabel("time (days)")
    ax.set_ylabel(r"$N_{A1} - N_{dep}$ ($\times 10^{-5}$)")
    panel_title(ax, "d", "N: A1 minus deposited simulation")

    # e, f: per-capita rates against N
    dep, A1, A2, A3 = d["deposited"], d["A1"], d["A2"], d["A3"]
    prolif = {
        "deposited": dep["r"] - dep["b"] * n_grid,
        "A1": A1["r"] / (1 + n_grid / A1["K"]),
        "A2": A2["r"] - A2["b"] * n_grid,
        # "A3": (A3["r"] - A3["c"] * n_grid) / (1 + n_grid / A3["K"]),
    }
    loss = {
        "deposited": np.full_like(n_grid, dep["gamma"]),
        "A1": A1["g"] / (1 + n_grid / A1["K"]),
        "A2": A2["g"] - A2["c"] * n_grid,
        # "A3": A3["g"] / (1 + n_grid / A3["K"]),
    }
    n_lo, n_hi = d["n_range"]
    for letter, curves, ylim, labels, title, ylabel in (
            ("e", prolif, prolif_ylim, prolif_labels, "Per-capita proliferation of N (T = I = 0)", "per day"),
            ("f", loss, loss_ylim, loss_labels, "Tumor-induced loss of N per unit T", "per day per unit T")):
        ax = axd[letter]
        ax.axvspan(n_lo, n_hi, color=PALETTE["accent"], alpha=LINE["band_alpha"], linewidth=0, zorder=0)
        for name, yv in curves.items():
            ax.plot(n_grid, yv, **SERIES[name])
            lx, ly, ha = labels[name]
            ax.text(lx, ly, name, ha=ha, va="center", fontsize=FONT["note_size"])
        ax.set_xscale("log")
        ax.set_xlim(*rate_xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([1e-2, 1, 1e2, 1e4, 1e6])
        ax.set_xlabel("normal-cell density N (model units, N(0) = 1)")
        ax.set_ylabel(ylabel)
        panel_title(ax, letter, title)
    axd["e"].text(math.sqrt(n_lo * n_hi), prolif_ylim[0] + 0.04, "observed", ha="center", va="bottom",
                  fontsize=FONT["note_size"], color=PALETTE["muted"])
    ax = axd["f"]
    for kv, lab, ha, dx in ((A1["K"], f"K = {A1['K']:.0f}", "left", 1.25), (A2["KT"], f"$K_T$ = {A2['KT']:.0f}", "right", 0.8)):
        ax.axvline(kv, color=PALETTE["muted"], linewidth=LINE["reference"], linestyle=(0, (1, 3)), zorder=1)
        ax.text(kv * dx, loss_ylim[0] + 0.08, lab, ha=ha, va="bottom", fontsize=FONT["note_size"], color=PALETTE["muted"])

    within = math.ceil(d["A2_s80009_max_rel_diff"] * 100)
    legend_below(fig, [
        Line2D([], [], marker="o", linestyle="none", markersize=3, markeredgewidth=0,
               label="stored data (sample s80008)", **SERIES["stored_data"]),
        series_line("deposited", "deposited model"),
        series_line("A1", f"A1 (returned for s80008), K = {A1['K']:.0f}"),
        series_line("A2", f"A2 (returned for s80007; s80009 within {within} per cent)"),
        # series_line("A3", f"A3 (s80007 front, not returned), K = {A3['K']:.0f}"),
        Patch(facecolor=PALETTE["accent"], alpha=LINE["band_alpha"], label=f"observed N range {n_lo:.3f} to {n_hi:.3f}"),
        Patch(facecolor=PALETTE["ink_2"], alpha=0.12, label="integration error of stored N (d)"),
    ], ncols=2)


def structure_tex(name: str) -> str:
    """A structure name such as '1 + v + y*v' as math text 'v' = c_0 + c_1 v + c_2 y v'."""
    terms = []
    for k, term in enumerate(name.split(" + ")):
        powers = re.findall(r"([yvu])(?:\*\*(\d+))?", term)
        monomial = " ".join(f"{s}^{{{p}}}" if p else s for s, p in powers)
        terms.append(f"c_{{{k}}}" + (f" {monomial}" if monomial else ""))
    return "$v' = " + " + ".join(terms) + "$"


def draw_clot(fig: Figure, d: dict) -> None:
    """Clot study: one panel per donor with the measured TEG record, the published model and the
    candidate structures, each candidate with its coefficients refitted to that donor.

    The published model is k3 y'' + y' = k1 u(t - k2) with the donor's published k1, k2, k3; every
    model is integrated over the donor's CAT curve u from y = 0.25 mm, y' = 0 at the first sample.
    Lower right of each panel: R-squared of each model against the measured record. All panels
    share one amplitude scale.
    """
    # ---- constants for this figure -----------------------------------------------------------
    data_every = 3                  # plot every 3rd of the 179 samples
    xlim, xticks = (0, 60), [0, 20, 40, 60]
    ylim, yticks = (0, 80), [0, 20, 40, 60, 80]
    # R-squared key in the empty lower right of each panel (axes coordinates): a line sample of
    # each model beside its value, the published model on top
    key_x = (0.595, 0.69)           # line sample
    value_x = 0.995                 # right edge of the values
    row_y0, row_dy = 0.04, 0.07     # lowest row, row spacing
    styles = ("candidate", "candidate_2", "candidate_3")
    # ------------------------------------------------------------------------------------------
    cands = d["candidates"][: len(styles)]
    names = ["candidate"] if len(cands) == 1 else [f"candidate {k + 1}" for k in range(len(cands))]
    t = d["t"]
    axs = fig.subplots(2, 5, sharex=True, sharey=True)
    for i, (ax, row) in enumerate(zip(axs.flat, d["donors"])):
        ax.scatter(t[::data_every], row["y"][::data_every], s=5, linewidths=0, zorder=2, **SERIES["stored_data"])
        ax.plot(t, row["published"]["y"], zorder=3, **SERIES["published"])
        for c, style in zip(cands, styles):
            ax.plot(t, row["candidates"][c["id"]]["y"], zorder=4, **SERIES[style])
        models = [("published", row["published"]["r2"])]
        models += [(style, row["candidates"][c["id"]]["r2"]) for c, style in zip(cands, styles)]
        for k, (style, r2) in enumerate(reversed(models)):
            yy = row_y0 + k * row_dy
            ax.plot(key_x, (yy, yy), transform=ax.transAxes, clip_on=False, **SERIES[style])
            ax.text(value_x, yy, f"{r2:.4f}", transform=ax.transAxes, ha="right", va="center",
                    fontsize=FONT["note_size"], color=PALETTE["ink_2"])
        ax.text(value_x, row_y0 + len(models) * row_dy, "$R^2$", transform=ax.transAxes, ha="right",
                va="center", fontsize=FONT["note_size"], color=PALETTE["muted"])
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        panel_title(ax, "abcdefghij"[i], f"Donor {row['donor']}")
    for ax in axs[1]:
        ax.set_xlabel("time (min)")
    for ax in axs[:, 0]:
        ax.set_ylabel("TEG amplitude (mm)")

    legend_below(fig, [
        Line2D([], [], marker="o", linestyle="none", markersize=3, markeredgewidth=0,
               label="measured TEG amplitude (every 3rd sample)", **SERIES["stored_data"]),
        series_line("published", "published model $k_3 y'' + y' = k_1 u(t - k_2)$, published $k_1, k_2, k_3$"),
    ] + [series_line(style, f"{n}: $y' = v$, {structure_tex(c['name'])}, refitted per donor")
         for n, c, style in zip(names, cands, styles)], ncols=1)


# =============================================================================================
# 5. REGISTRY: output stem, aspect ratio (height / width), loader and draw function per figure.
# =============================================================================================

@dataclass(frozen=True)
class FigureSpec:
    key: str
    stem: str                         # output file name without extension
    aspect: float                     # height / width; --width or --height fixes the other side
    load: Callable[[Path], dict]
    draw: Callable[[Figure, dict], None]
    inputs: tuple[str, ...]           # files read (for --list)


FIGURES = [
    FigureSpec("fig06", "fig06_axis_recovery_by_level", 0.62, load_axes, draw_fig06,
               tuple(AXIS_SUMMARY.format(axis=a) for a in AXES) + (REPLICATES,)),
    FigureSpec("fig09", "fig09_lost_pair_classes", 0.66, load_lost_classes, draw_fig09,
               (LOST_CLASSES,) + tuple(AXIS_SUMMARY.format(axis=a) for a in AXES)),
    FigureSpec("fig10_12", "fig10_12_case1023_states_and_rates", 1.18, load_case1023, draw_fig10_12,
               (CASE_1023, UNRECOVERED, LITERATURE)),
    FigureSpec("clot", "clot_donor_fits", 0.66, load_clot, draw_clot, (CLOT_FITS,)),
]

DEFAULT_WIDTH_IN = 7.0
DEFAULT_DPI = 300


def figure_size(aspect: float, width: float | None, height: float | None) -> tuple[float, float]:
    """(width, height) in inches from one given side and the figure's aspect ratio."""
    if height is not None:
        return height / aspect, height
    w = width if width is not None else DEFAULT_WIDTH_IN
    return w, w * aspect


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=here.parents[1], help="archive root (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=here / "out", help="output directory (default: %(default)s)")
    ap.add_argument("--only", nargs="+", choices=[f.key for f in FIGURES], help="draw only these figures")
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--width", type=float, help=f"figure width in inches (default {DEFAULT_WIDTH_IN})")
    size.add_argument("--height", type=float, help="figure height in inches (width follows the aspect ratio)")
    ap.add_argument("--dpi", type=float, default=DEFAULT_DPI, help="PNG resolution (default: %(default)s)")
    ap.add_argument("--formats", nargs="+", default=["png", "svg"], choices=["png", "svg", "pdf"],
                    help="output formats (default: png svg)")
    ap.add_argument("--list", action="store_true", help="print figure keys, stems, aspect ratios and inputs, then exit")
    a = ap.parse_args()

    specs = [f for f in FIGURES if a.only is None or f.key in a.only]
    if a.list:
        for f in specs:
            w, h = figure_size(f.aspect, a.width, a.height)
            print(f"{f.key}: {f.stem}  aspect {f.aspect}  ({w:.2f} x {h:.2f} in)")
            for p in f.inputs:
                print("    ", p)
        return

    apply_theme()
    root = a.root.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in specs:
        data = f.load(root)
        fig = plt.figure(figsize=figure_size(f.aspect, a.width, a.height), layout="constrained")
        f.draw(fig, data)
        for fmt in a.formats:
            path = a.out / f"{f.stem}.{fmt}"
            # No timestamp in SVG/PDF metadata, so an unchanged figure gives an identical file.
            meta = {"Date": None} if fmt in ("svg", "pdf") else {}
            fig.savefig(path, dpi=a.dpi, metadata=meta)
            print("wrote", path)
        plt.close(fig)


if __name__ == "__main__":
    main()
