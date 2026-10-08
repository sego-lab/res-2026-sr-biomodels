"""Diagnostic: PySR evaluation rate and front, pointwise c13 vs weak-form objective, same rows.
BIOMD0000000275 F, m101-n40-h8, s80007, random_state 7, 180 s each, c13 pysr_params unchanged."""
import json, os, sys, time, re, io, contextlib
import numpy as np
os.environ.setdefault("JULIA_NUM_GC_THREADS", "1")
from srcontrol import perturb_d_weak as w
params = json.load(open("runs/g4/configs/c13.json"))["pysr_params"]
params = {**params, "random_state": 7, "deterministic": False}
from pysr import PySRRegressor
inp = w.pysr_inputs(101, 40, 80007, "BIOMD0000000275", "F", 8)
s = w.load_weak(101, 40, 80007, "BIOMD0000000275")
X = inp["X"]; i = s["species"].index("F")
y_pw = s["X"][..., i]  # placeholder replaced below
import numpy as np
from srcontrol.perturb_d_weak import sample_path
with np.load(sample_path(101, 80007, "BIOMD0000000275")) as z:
    y_pw = np.asarray(z["dXdt"], float)[:40, :, i].reshape(-1)
out = {}
for mode in ("pointwise", "weak"):
    kw = dict(params, output_directory=f"runs/perturb-d/weak-form-probe/pysr-{mode}", verbosity=1, progress=False)
    if mode == "weak":
        reg = PySRRegressor(**kw, loss_function=inp["loss_function"]); yy = inp["y"]; wts = inp["weights"]
    else:
        reg = PySRRegressor(**kw); yy = y_pw; wts = None
    t0 = time.time()
    reg.fit(X, yy, weights=wts, variable_names=inp["variable_names"]) if wts is not None else reg.fit(X, yy, variable_names=inp["variable_names"])
    hof = reg.equations_[["complexity", "loss", "equation"]].to_dict("records")
    out[mode] = {"wall_s": time.time() - t0, "var_y": float(np.var(inp["y_centers"]) if mode == "weak" else np.var(yy)), "front": hof}
    print(mode, "wall", round(time.time() - t0, 1), flush=True)
json.dump(out, open("runs/perturb-d/weak-form-probe/rate_probe.json", "w"), indent=1)
