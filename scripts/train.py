#!/usr/bin/env python
"""Train GeoNeSy on the official CROHME 2023 training split."""
import argparse, json, logging, os, sys, time
import yaml

from geonesy.evaluation.runner import evaluate
from geonesy.learning.trainer import train
from geonesy.recognition.cache import load_summaries

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/crohme.yaml")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
os.environ.setdefault("CROHME23_ROOT", cfg["data_root"])
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from geonesy.data import crohme
if not crohme.available(cfg["data_root"]):
    sys.exit("CROHME 2023 not found – run scripts/prepare_crohme.sh first")
limit = a.limit or cfg.get("train_limit")
t = time.time()
ti, ts = load_summaries("train", cfg["cache_dir"], limit, cfg["workers"])
vi, vs = load_summaries("val", cfg["cache_dir"], None, cfg["workers"])
rec, hist = train(ti, ts, vi, vs, cfg, evaluate_fn=lambda r, i, s: evaluate(r, i, s, workers=cfg["workers"]))
rec.save(cfg["model_path"])
json.dump(hist, open("results/train_history.json", "w"), indent=1, default=str)
print(f"saved {cfg['model_path']} in {time.time()-t:.0f}s")
