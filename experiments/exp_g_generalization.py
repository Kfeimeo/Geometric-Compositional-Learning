"""Experiment G – compositional generalisation.  These are NON-official splits
carved out of the official train/val data and must be read separately from
the benchmark numbers of experiments C/D."""
import pickle, time
import numpy as np
from common import save, need_data, CACHE
from geonesy.data.symlg import read_symlg
from geonesy.evaluation.runner import evaluate
from geonesy.learning.trainer import train
from geonesy.recognition.cache import load_summaries
from geonesy.recognition.pipeline import Recognizer

need_data()
full = Recognizer.load("results/model.pkl")
cfg = dict(full.meta["config"])
cfg.update(tune=False, w_lm=full.w_lm, w_cls=full.w_cls, w_rel=full.w_rel, segmenter=dict(full.seg_cfg.__dict__))
ti, ts = load_summaries("train", CACHE)
vi, vs = load_summaries("val", CACHE)


def info(items):
    out = []
    for it in items:
        d = None
        if it.lg is not None:
            g = read_symlg(it.lg)
            if not g.issues and g.labels:
                cp = g.canonical_paths()
                d = {"n": len(g.labels), "depth": max(sum(r != "Right" for r in p) for p in cp.values()),
                     "sup_on_paren": any(r == "Sup" and g.labels[p] == ")" for p, c, r in g.edges),
                     "frac_in_sqrt": any(r == "Inside" and g.labels[p] == "\\sqrt" and
                                         any(q == c and r2 in ("Above", "Below") for q, _, r2 in g.edges)
                                         for p, c, r in g.edges)}
        out.append(d)
    return out


tinfo, vinfo = info(ti), info(vi)
splits = {
    "length (train: <=8 symbols; test: >8 symbols)": (lambda d: d["n"] <= 8, lambda d: d["n"] > 8),
    "depth (train: nesting depth <=1; test: depth >=2)": (lambda d: d["depth"] <= 1, lambda d: d["depth"] >= 2),
    "combination (train: no superscript on ')'; test: has it)": (lambda d: not d["sup_on_paren"], lambda d: d["sup_on_paren"]),
}
out = {"note": "self-defined splits; metrics self-implemented; weights reused from the full model (no re-tuning)",
       "splits": {}}
for name, (keep, test) in splits.items():
    tr = [k for k, d in enumerate(tinfo) if d and keep(d)]
    ood = [k for k, d in enumerate(vinfo) if d and test(d)]
    iid = [k for k, d in enumerate(vinfo) if d and keep(d)]
    t0 = time.time()
    rec, _ = train([ti[k] for k in tr], [ts[k] for k in tr], [], [], cfg)
    r = {"n_train_expr": len(tr), "n_train_removed": sum(1 for d in tinfo if d) - len(tr),
         "n_test_ood": len(ood), "n_test_iid": len(iid), "train_seconds": time.time() - t0}
    for bucket, idx in (("ood", ood), ("iid", iid)):
        if len(idx) > 600:
            idx = idx[:: max(1, len(idx) // 600)][:600]
        I, S = [vi[k] for k in idx], [vs[k] for k in idx]
        for mname, model in (("restricted", rec), ("full", full)):
            for mode in ("auto", "oracle_seg+label"):
                rep = evaluate(model, I, S, mode)
                r[f"{bucket}/{mname}/{mode}"] = {k: rep[k] for k in ("n", "expression_rate", "structure_rate") if k in rep}
                print(name, bucket, mname, mode, r[f"{bucket}/{mname}/{mode}"])
    out["splits"][name] = r
save("exp_g_generalization", out)
