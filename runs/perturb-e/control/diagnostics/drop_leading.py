"""perturb-e diagnostic (2026-10-16): target error with the first retained times dropped.

No fit. Target error e = ||y - f_dep(X)|| / ||y|| per (seed, model, equation) for the order-p
finite-difference targets of stage (a) (p in {2, 4, 6, 8}, srcontrol.perturb_e_pilot operators,
unchanged) on the 101 full-window times, with the first k retained rows dropped (rows
t_{1+k}..t_100, k = 0..4; k = 0 is the stage (a) row set t_1..t_100), and with only the rows whose
stencil is centred (t_{p/2}..t_{100-p/2}). Reads deposited_rhs for the reported e only; decides
nothing.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import srcontrol.perturb_e_pilot as pp
import srcontrol.perturb_e_control as pc
import srcontrol.perturb_c_level_int as li
from srcontrol.estimate import deposited_column

assert "pysr" not in sys.modules and "roadrunner" not in sys.modules
OUT = Path("runs/perturb-e/control/diagnostics/drop_leading.json")
specs = li.model_specs()
classes = pp.kinetic_classes(specs)
ops = {p: pp.fd_operator_u(p)[0] for p in (2, 4, 6, 8)}
KS = (0, 1, 2, 3, 4)
rows = []
for seed in (80007, 80008, 80009):
    for spec in specs:
        mid = spec["model_id"]
        with np.load(f"runs/perturb-e/control/source/s{seed}/{mid}.npz") as z:
            t, X, species = z["t"], z["X"], [str(s) for s in z["species"]]
        t101, x101 = t[0::16], X[:, 0::16, :]
        xr = x101[:, 1:, :]                                    # rows t_1..t_100
        for p, d in ops.items():
            y = pp.fd_target(d, t101, x101)                    # (R, 100, S)
            for eq in spec["record"]["equations"]:
                si = species.index(eq["variable"])
                yy = y[:, :, si]
                fd = deposited_column(spec["record"], eq, xr, species)
                r = yy - fd
                rec = {"seed": seed, "model": mid, "var": eq["variable"],
                       "cls": classes[(mid, eq["variable"])], "p": p}
                for k in KS:
                    rec[f"k{k}"] = float(np.linalg.norm(r[:, k:]) / np.linalg.norm(yy[:, k:]))
                lo, hi = p // 2 - 1, 100 - p // 2              # centred rows t_{p/2}..t_{100-p/2}
                rec["centred"] = float(np.linalg.norm(r[:, lo:hi]) / np.linalg.norm(yy[:, lo:hi]))
                ss = (r ** 2).sum(axis=0)
                rec["share_t1"] = float(ss[0] / ss.sum())
                rec["share_t2"] = float(ss[1] / ss.sum())
                rows.append(rec)
summ = {}
for p in (2, 4, 6, 8):
    sub = [r for r in rows if r["p"] == p]
    assert len(sub) == 111
    s = {}
    for key in [f"k{k}" for k in KS] + ["centred"]:
        s[key] = {c: float(np.median([r[key] for r in sub if c == "all" or r["cls"] == c]))
                  for c in ("all", "mass_action", "saturating")}
        s[key]["q75_saturating"] = float(np.quantile([r[key] for r in sub if r["cls"] == "saturating"], 0.75))
        s[key]["count_le_0.05"] = int(sum(r[key] <= 0.05 for r in sub))
    s["median_share_t1"] = float(np.median([r["share_t1"] for r in sub]))
    s["median_share_t2"] = float(np.median([r["share_t2"] for r in sub]))
    summ[f"fd{p}"] = s
# p = 2 k = 0 must equal the pilot's e
pil = json.load(open("runs/perturb-e/control/pilot.json"))
OUT.write_text(json.dumps({"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           "summary": summ, "rows": rows}, indent=1))
for v, s in summ.items():
    print(v, "share_t1 %.3f share_t2 %.3f" % (s["median_share_t1"], s["median_share_t2"]))
    for key in [f"k{k}" for k in KS] + ["centred"]:
        x = s[key]
        print(f"  {key:8s} all {x['all']:.3e} ma {x['mass_action']:.3e} sat {x['saturating']:.3e} "
              f"sat_q75 {x['q75_saturating']:.3e} n(e<=0.05) {x['count_le_0.05']}")
