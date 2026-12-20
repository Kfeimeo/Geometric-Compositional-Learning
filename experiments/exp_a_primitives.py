"""Experiment A – primitive reconstruction on real CROHME ink (val subset)."""
import time
import numpy as np
from common import save, need_data
from geonesy.data.crohme import iter_items
from geonesy.data.inkml import read_ink
from geonesy.geometry.fitting import FitConfig, expression_unit, extract_primitives

need_data()
items = list(iter_items("val"))[::6][:280]
inks = [read_ink(it.inkml) for it in items]
rows = []
grid = [(types, lam) for types in (("Segment",), ("Segment", "Arc"), ("Segment", "Arc", "Bezier"))
        for lam in (0.25, 0.5, 1.0, 2.0)]
TAU = 0.08
for types, lam in grid:
    cfg = FitConfig(types=types, lam=lam, top_k=3)
    n = 0; rms2 = 0.0; mx = []; nprim = 0; npar = 0; nraw = 0; t0 = time.perf_counter(); ok1 = ok3 = 0; kinds = {}
    for ink in inks:
        strokes = [s for s in ink.strokes if len(s)]
        unit, org = expression_unit(strokes)
        for sid, s in enumerate(strokes):
            fits = extract_primitives(s, unit, org, sid, cfg)
            f = fits[0]
            n += 1
            L = [p.curve.length() for p in f.prims]
            w = np.array(L) + 1e-9
            rms2 += float(np.sum(w * np.array([p.rms for p in f.prims]) ** 2) / w.sum())
            mx.append(f.max_err)
            nprim += len(f.prims); npar += f.complexity; nraw += 2 * len(s)
            ok1 += f.max_err <= TAU
            ok3 += min(g.max_err for g in fits) <= TAU
            for p in f.prims:
                kinds[p.kind] = kinds.get(p.kind, 0) + 1
    dt = time.perf_counter() - t0
    rows.append({"types": "+".join(types), "lambda": lam, "strokes": n, "rms_units": float(np.sqrt(rms2 / n)),
                 "max_err_p50": float(np.median(mx)), "max_err_p95": float(np.percentile(mx, 95)),
                 "prims_per_stroke": nprim / n, "params_per_stroke": npar / n, "compression_ratio": nraw / npar,
                 "ms_per_stroke": 1000 * dt / n, f"top1_recall@{TAU}": ok1 / n, f"top3_recall@{TAU}": ok3 / n,
                 "kinds": kinds})
    print(rows[-1])
save("exp_a_primitives", {"note": "unit = median stroke size of the expression; rms is arc-length aligned",
                          "n_expressions": len(inks), "rows": rows})
