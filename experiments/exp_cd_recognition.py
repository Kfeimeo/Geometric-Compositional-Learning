"""Experiments C + D – symbol and structure recognition on the official splits.
Metrics are self-implemented (see geonesy.evaluation.metrics), NOT lgeval."""
import sys, time
from collections import Counter
import numpy as np
from common import save, need_data, CACHE
from geonesy.evaluation.runner import evaluate
from geonesy.recognition.cache import load_summaries
from geonesy.recognition.dataset import build_examples
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.symbols import JUNK

need_data()
rec = Recognizer.load("results/model.pkl")
out = {"C": {}, "D": {}}
for split in ("val", "test"):
    items, summ = load_summaries(split, CACHE)
    for subset in sorted({it.subset for it in items}):
        ii = [k for k, it in enumerate(items) if it.subset == subset]
        its, ss = [items[k] for k in ii], [summ[k] for k in ii]
        # ---- C: oracle segmentation ------------------------------------------------
        X, y, _, _ = build_examples(its, ss, with_junk=False)
        y = np.array(y)
        lp = rec.clf.log_posterior(X)
        lp[:, rec.clf.classes.index(JUNK)] = -np.inf
        order = np.argsort(-lp, axis=1)[:, :5]
        cls = np.array(rec.clf.classes)
        top1 = cls[order[:, 0]]
        conf = Counter((a, b) for a, b in zip(y, top1) if a != b)
        per_class = {c: float((top1[y == c] == c).mean()) for c in sorted(set(y))}
        out["C"][f"{split}/{subset}"] = {
            "n_symbols": len(y), "top1": float((top1 == y).mean()),
            "top5": float((cls[order] == y[:, None]).any(1).mean()),
            "top_confusions(gt,pred,count)": [(a, b, n) for (a, b), n in conf.most_common(25)],
            "worst_classes": sorted(per_class.items(), key=lambda kv: kv[1])[:15]}
        print(split, subset, "C", out["C"][f"{split}/{subset}"]["top1"], out["C"][f"{split}/{subset}"]["top5"])
        # ---- D: structure --------------------------------------------------------------
        for mode in ("auto", "oracle_seg", "oracle_seg+label"):
            t0 = time.time()
            rep = evaluate(rec, its, ss, mode)
            rep["wall_seconds"] = time.time() - t0
            out["D"][f"{split}/{subset}/{mode}"] = rep
            print(split, subset, mode, round(rep["expression_rate"], 4), round(rep["structure_rate"], 4))
save("exp_cd_recognition", out)
