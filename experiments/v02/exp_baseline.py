"""Reproduce the v0.1 baseline (unchanged model results/model.pkl) and record the full provenance.
Usage: python experiments/v02/exp_baseline.py [--subsets CROHME2023_test CROHME2023_val]"""
import argparse, time
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--subsets", nargs="*", default=["CROHME2023_val", "CROHME2023_test"])
a = ap.parse_args()
from geonesy.evaluation.runner import evaluate
from geonesy.recognition.pipeline import Recognizer
from geonesy.recognition.dataset import build_examples

rec = Recognizer.load(MODEL)
res = {"model_file": str(MODEL.relative_to(ROOT)), "model_config": rec.meta.get("config"),
       "segmenter": rec.seg_cfg.__dict__, "parser": rec.parse_cfg.__dict__, "fit": rec.fit_cfg.__dict__,
       "weights": {"w_cls": rec.w_cls, "w_rel": rec.w_rel, "w_lm": rec.w_lm}, "runs": {}, "metric": "self-implemented symLG comparison (unofficial)"}
split_of = {"CROHME2023_val": "val", "CROHME2016_test": "val", "CROHME2023_test": "test", "CROHME2019_test": "test"}
for sub in a.subsets:
    items, summ = load_split(split_of[sub], sub)
    fp = dataset_fingerprint(items)
    rows_out = []
    for mode in ("auto", "oracle_seg", "oracle_seg+label"):
        t0 = time.time()
        rep, rows = evaluate(rec, items, summ, mode=mode, return_rows=True)
        rep["wall_seconds"] = time.time() - t0
        rep["n_total_files"] = len(items)
        res["runs"][f"{sub}/{mode}"] = rep
        print(sub, mode, {k: round(v, 4) for k, v in rep.items() if k in ("expression_rate", "structure_rate", "n")}, flush=True)
        rows_out += [{"subset": sub, "mode": mode, "stem": r[0], "exact": int(r[1]), "structure": int(r[2]), "ted": r[3],
                      "latex": r[4]} for r in rows]
    write_rows(out_dir("baseline") / f"per_sample_{sub}.csv.gz", rows_out)
    # isolated symbols (ground-truth grouping)
    X, y, _, _ = build_examples(items, summ, with_junk=False)
    lp = rec.clf.log_posterior(X); lp[:, rec.clf.classes.index("<junk>")] = -np.inf
    order = np.argsort(-lp, 1)[:, :10]
    cls = np.array(rec.clf.classes)
    hit = cls[order] == np.array(y)[:, None]
    res["runs"][f"{sub}/isolated"] = {"n": len(y), **{f"top{k}": float(hit[:, :k].any(1).mean()) for k in (1, 3, 5, 10)}}
    res.setdefault("datasets", {})[sub] = fp
    print(sub, res["runs"][f"{sub}/isolated"], flush=True)
res["meta"] = run_meta()
jdump(out_dir("baseline") / "baseline.json", res)
