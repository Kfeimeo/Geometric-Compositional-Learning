"""Milestone 10 probe: offline PNG -> skeleton polylines -> the same online pipeline.
Feasibility probe only (model trained on online ink, no retraining)."""
import time
import numpy as np
from PIL import Image
from common import save, need_data
from geonesy.data.crohme import iter_items
from geonesy.data.symlg import read_symlg, SymLG
from geonesy.evaluation.metrics import symlg_compare
from geonesy.offline.trace import image_to_ink
from geonesy.recognition.pipeline import Recognizer

need_data()
rec = Recognizer.load("results/model.pkl")
items = [it for it in iter_items("val", subsets=["CROHME2023_val"]) if it.png and it.lg][:120]
n = ok = st = 0; t0 = time.time(); nstrokes = []
for it in items:
    g = read_symlg(it.lg)
    if g.issues:
        continue
    ink = image_to_ink(np.array(Image.open(it.png)))
    nstrokes.append(len(ink.strokes))
    try:
        r = rec.recognize(ink)
        pred = SymLG(labels=r.labels(), edges=r.edges())
        c = symlg_compare(pred, SymLG(labels={k: ("COMMA" if v == "," else v) for k, v in g.labels.items()}, edges=g.edges))
        ok += bool(c.get("exact")); st += bool(c.get("structure"))
    except Exception as e:
        pass
    n += 1
save("exp_offline", {"n": n, "expression_rate": ok / n, "structure_rate": st / n, "mean_polylines": float(np.mean(nstrokes)),
                     "seconds_per_image": (time.time() - t0) / n,
                     "note": "online-trained model applied to skeleton polylines ordered left-to-right; no offline training"})
print(n, ok / n, st / n)
