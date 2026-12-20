#!/usr/bin/env python
"""Evaluate a trained model on an official split (self-implemented metrics)."""
import argparse, json, os
import yaml

from geonesy.evaluation.runner import evaluate
from geonesy.recognition.cache import load_summaries
from geonesy.recognition.pipeline import Recognizer

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/crohme.yaml")
ap.add_argument("--split", default="test", choices=["val", "test"])
ap.add_argument("--subset", default=None, help="e.g. CROHME2023_test")
ap.add_argument("--mode", default="auto", choices=["auto", "oracle_seg", "oracle_seg+label"])
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--write-lg", default=None, help="directory for predicted .lg files (usable with official lgeval)")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
rec = Recognizer.load(cfg["model_path"])
items, summ = load_summaries(a.split, cfg["cache_dir"], None, cfg["workers"])
if a.subset:
    keep = [k for k, it in enumerate(items) if it.subset == a.subset]
    items, summ = [items[k] for k in keep], [summ[k] for k in keep]
if a.limit:
    items, summ = items[:a.limit], summ[:a.limit]
if a.write_lg:
    os.makedirs(a.write_lg, exist_ok=True)
    for it, es in zip(items, summ):
        r = rec.recognize_summary(es)
        open(os.path.join(a.write_lg, it.stem + ".lg"), "w").write(r.symlg(it.stem))
rep = evaluate(rec, items, summ, a.mode, cfg["workers"])
print(json.dumps(rep, indent=1))
print("NOTE: metrics are computed by geonesy.evaluation.metrics, not by the official lgeval tool.")
