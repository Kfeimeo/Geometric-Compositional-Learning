"""Staged training (Phases 1-4, 7).  Every estimator is closed-form / EM /
coordinate search; no end-to-end back-propagation.  The update log records
which inverse type each parameter update used."""
from __future__ import annotations

import json
import logging
import time
from collections import Counter

import numpy as np

from ..data.inkml import read_annotated
from ..data.symlg import read_symlg
from ..grammar.relations import RelationModel, role_samples
from ..recognition.dataset import build_examples, gt_groups
from ..recognition.pipeline import Recognizer
from ..recognition.segment import SegmenterConfig
from ..recognition.summary import group_bbox
from ..recognition.symbols import GaussianMixtureClassifier

log = logging.getLogger("geonesy.train")


def relation_training_samples(items, summaries):
    out, used, skipped = [], 0, Counter()
    for it, es in zip(items, summaries):
        if isinstance(es, Exception) or it.lg is None:
            skipped["no summary/lg"] += 1
            continue
        g = read_symlg(it.lg)
        if g.issues:
            skipped["lg issues"] += 1
            continue
        ann = read_annotated(it.inkml)
        boxes = {href: group_bbox(es, idx) for _, idx, href in gt_groups(ann, es) if href}
        if set(g.labels) - set(boxes):
            skipped["unaligned symbols"] += 1
            continue
        out.extend(role_samples(g.edges, g.labels, boxes))
        used += 1
    return out, used, dict(skipped)


def train(train_items, train_summ, val_items, val_summ, cfg: dict, evaluate_fn=None) -> tuple[Recognizer, dict]:
    hist = {"phases": [], "updates": []}
    t0 = time.time()
    # ---- Phase 2: symbols (ML / k-means EM; "set-valued": none, closed form) ----
    X, y, meta, skipped = build_examples(train_items, train_summ, seed=cfg.get("seed", 0))
    clf = GaussianMixtureClassifier(per_component=cfg.get("per_component", 30),
                                    max_components=cfg.get("max_components", 24),
                                    shrink=cfg.get("shrink", 0.4), seed=cfg.get("seed", 0)).fit(X, y)
    hist["phases"].append({"phase": 2, "n_examples": len(y), "skipped_expr": skipped, **clf.stats,
                           "seconds": time.time() - t0})
    hist["updates"].append({"what": "symbol mixture", "type": "closed-form ML + k-means (EM-style)"})
    log.info("phase 2 done: %s", hist["phases"][-1])
    # ---- Phase 3: relations (closed-form ML) ----
    t1 = time.time()
    samples, used, sk = relation_training_samples(train_items, train_summ)
    rel = RelationModel(shrink=cfg.get("rel_shrink", 0.3), min_count=cfg.get("rel_min_count", 60)).fit(samples)
    hist["phases"].append({"phase": 3, "n_role_samples": len(samples), "expressions_used": used, "skipped": sk,
                           "seconds": time.time() - t1})
    hist["updates"].append({"what": "relation gaussians", "type": "closed-form ML"})
    log.info("phase 3 done: %s", hist["phases"][-1])
    # ---- stroke-pair merge/split model (closed-form ML mixture) ----
    from ..recognition.segment import pair_features
    from ..grammar.language import LabelBigram
    PX, py = [], []
    graphs = []
    for it, es in zip(train_items, train_summ):
        if isinstance(es, Exception):
            continue
        ann = read_annotated(it.inkml)
        owner = {}
        for gi, (_, idx, _) in enumerate(gt_groups(ann, es)):
            for i in idx:
                owner[i] = gi
        for k in range(len(es.strokes) - 1):
            if k in owner and k + 1 in owner:
                PX.append(pair_features(es, k, k + 1))
                py.append("merge" if owner[k] == owner[k + 1] else "split")
        if it.lg is not None:
            g = read_symlg(it.lg)
            if not g.issues:
                graphs.append(g)
    pair_clf = GaussianMixtureClassifier(per_component=400, max_components=24, shrink=0.2).fit(np.array(PX), py)
    lm = LabelBigram().fit(graphs)
    hist["phases"].append({"phase": "3b", "n_pairs": len(py), "merge_frac": float(np.mean(np.array(py) == "merge")),
                           "lm_graphs": len(graphs)})
    hist["updates"].append({"what": "pair model + label bigram", "type": "closed-form ML / counts"})
    rec = Recognizer(clf, rel, pair_clf=pair_clf, lm=lm, w_lm=cfg.get("w_lm", 1.0), seg_cfg=SegmenterConfig(**cfg.get("segmenter", {})),
                     w_cls=cfg.get("w_cls", 1.0), w_rel=cfg.get("w_rel", 1.0))
    # ---- Phase 4/7: coordinate search on global weights with accept / reject ----
    if evaluate_fn is not None and cfg.get("tune", True):
        n = cfg.get("tune_n", 300)
        vi, vs = val_items[:n], val_summ[:n]
        base = evaluate_fn(rec, vi, vs)["expression_rate"]
        hist["updates"].append({"what": "baseline", "val_expr_rate": base})
        grid = {
            ("seg", "unexplained"): [-4.0, -8.0, -14.0],
            ("seg", "bias1"): [-1.0, 0.0, 1.0, 2.0],
            ("seg", "w_pair"): [0.5, 2.0, 3.0],
            ("top", "w_lm"): [0.0, 0.5, 2.0],
            ("top", "w_rel"): [0.5, 1.0, 2.0],
            ("top", "w_cls"): [0.5, 1.0, 2.0],
        }
        for (grp, name), values in grid.items():
            for v in values:
                old_seg, old = rec.seg_cfg, (rec.w_rel, rec.w_cls, rec.w_lm)
                if grp == "seg":
                    kw = dict(rec.seg_cfg.__dict__)
                    if name == "bias1":
                        kw["bias"] = (v,) + tuple(kw["bias"][1:])
                    else:
                        kw[name] = v
                    if kw == old_seg.__dict__:
                        continue
                    rec.seg_cfg = SegmenterConfig(**kw)
                else:
                    if getattr(rec, name) == v:
                        continue
                    setattr(rec, name, v)
                r = evaluate_fn(rec, vi, vs)["expression_rate"]
                accept = r > base
                hist["updates"].append({"what": f"{name}={v}", "type": "local coordinate proposal",
                                        "val_expr_rate": r, "accepted": bool(accept)})
                log.info("proposal %s=%s -> %.4f (%s)", name, v, r, "accept" if accept else "reject")
                if accept:
                    base = r
                else:
                    rec.seg_cfg = old_seg
                    rec.w_rel, rec.w_cls, rec.w_lm = old
    rec.meta = {"history": hist, "config": cfg}
    return rec, hist
