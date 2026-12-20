"""Evaluate a Recognizer on an official split (prediction and ground truth
are read through separate code paths; see data.inkml)."""
from __future__ import annotations

import time
from multiprocessing import Pool

from ..data.inkml import InkInput, read_annotated, read_ink
from ..data.symlg import SymLG, read_symlg
from ..grammar.hypergraph import SymHyp
from ..recognition.dataset import gt_groups
from ..recognition.features import symbol_features
from ..recognition.summary import group_bbox
from .metrics import Aggregate, stroke_level, symlg_compare, tree_edit_distance

_REC = None


def predict_one(rec, es, oracle_seg=None, oracle_labels=False):
    if oracle_seg is None:
        return rec.recognize_summary(es)
    import numpy as np
    syms = []
    for k, (lab, idx, _) in enumerate(sorted(oracle_seg, key=lambda g: g[1])):
        x = symbol_features(es, idx)
        lp = rec.clf.log_posterior(x)[0]
        j = rec.clf.classes.index("<junk>")
        lp[j] = -np.inf
        lp = lp - np.log(np.exp(lp - lp.max()).sum()) - lp.max()
        order = np.argsort(-lp)[:5]
        alts = tuple((rec.clf.classes[i], float(lp[i])) for i in order)
        label, logp = (lab, 0.0) if oracle_labels else alts[0]
        syms.append(SymHyp(k, idx, label, logp, group_bbox(es, idx), ((lab, 0.0),) if oracle_labels else alts))
    return rec.recognize_summary(es, oracle_symbols=syms)


def _work(args):
    it, es, mode = args
    t0 = time.perf_counter()
    ann = None
    if isinstance(es, Exception) or it.lg is None:
        return None
    gt = read_symlg(it.lg)
    oracle = None
    if mode != "auto":
        ann = read_annotated(it.inkml)
        oracle = gt_groups(ann, es)
        if not oracle:
            return None
    r = predict_one(_REC, es, oracle, oracle_labels=(mode == "oracle_seg+label"))
    dt = time.perf_counter() - t0
    pred = SymLG(labels=r.labels(), edges=r.edges())
    d = symlg_compare(pred, gt)
    d["le1"] = d["sym_errors"] + d["rel_errors"] <= 2      # one substitution = 2 set differences
    d["le2"] = d["sym_errors"] + d["rel_errors"] <= 4
    d["ted"] = tree_edit_distance(pred, gt)
    # stroke-level metrics (annotation read AFTER prediction, evaluation only)
    ann = ann or read_annotated(it.inkml)
    idx = {t: i for i, t in enumerate(ann.ink.trace_ids)}
    gts = {s.href: (frozenset(idx[t] for t in s.trace_ids if t in idx), "COMMA" if s.label == "," else s.label)
           for s in ann.symbols if s.href}
    ps = {s.sid: (frozenset(s.strokes), "COMMA" if s.label == "," else s.label) for s in r.symbols}
    d.update(stroke_level(ps, r.edges(), gts, gt.edges))
    return d, dt, r.latex, it.stem


def evaluate(rec, items, summaries, mode: str = "auto", workers: int = 4, return_rows: bool = False):
    """mode: 'auto' (real inference) | 'oracle_seg' | 'oracle_seg+label' (diagnostics)."""
    global _REC
    _REC = rec
    agg = Aggregate()
    rows, tsum = [], 0.0
    with Pool(workers) as pool:
        for res in pool.imap(_work, [(it, es, mode) for it, es in zip(items, summaries)], chunksize=16):
            if res is None:
                continue
            d, dt, latex, stem = res
            agg.add(d)
            tsum += dt
            if return_rows:
                rows.append((stem, d["exact"], d["structure"], d["ted"], latex, d))
    rep = agg.report()
    rep["mode"] = mode
    rep["mean_parse_seconds"] = tsum / max(agg.n, 1)
    return (rep, rows) if return_rows else rep
