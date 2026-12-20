"""Symbol segmentation by K-best dynamic programming over the time-ordered
stroke sequence.

State j = "strokes [0, j) are explained".  Transitions:
  * a group g = strokes [i, j) (size <= 4, spatial gate) explained as a symbol:
      score = log P(symbol | g) + bias[size]      (P(symbol)=1-P(junk))
  * a single stroke left UNEXPLAINED: explicit cost ``unexplained``.
Dependencies between segmentation and classification are kept: every group
keeps its top-k label alternatives for the structural parser.

Assumption (measured, see docs/experiments.md): symbols are contiguous in
time (violated by 0.46 % of training symbols -> guaranteed errors there).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..grammar.hypergraph import SymHyp
from .dataset import MAX_GROUP, candidate_groups
from .features import symbol_features
from .summary import ExprSummary, group_bbox
from .symbols import JUNK, GaussianMixtureClassifier


@dataclass
class SegmenterConfig:
    bias: tuple = (0.0, 0.0, 0.0, 0.0)   # per group size 1..4
    unexplained: float = -8.0
    top_k: int = 3
    alt_k: int = 5
    gap: float = 0.6
    w_pair: float = 1.0


PAIR_NAMES = ("min_dist", "dx_center", "dy_center", "h_overlap", "v_overlap", "log_size_a", "log_size_b",
              "crossings", "penup_jump")


def pair_features(es: ExprSummary, i: int, j: int) -> np.ndarray:
    """Explicit geometric relation between two strokes (merge/split evidence)."""
    from ..predicates.curves import _polyline_intersections
    a, b = es.strokes[i], es.strokes[j]
    A = np.concatenate([p.pts for p in a.prims])
    B = np.concatenate([p.pts for p in b.prims])
    D = np.linalg.norm(A[:, None] - B[None], axis=-1)
    ba, bb = a.bbox, b.bbox
    wa, ha, wb, hb = ba[2] - ba[0], ba[3] - ba[1], bb[2] - bb[0], bb[3] - bb[1]
    ho = (min(ba[2], bb[2]) - max(ba[0], bb[0])) / max(min(wa, wb), 0.05)
    vo = (min(ba[3], bb[3]) - max(ba[1], bb[1])) / max(min(ha, hb), 0.05)
    cross = 0
    for p in a.prims:
        for q in b.prims:
            if p.kind and q.kind:
                cross += len(_polyline_intersections(p.pts, q.pts))
    return np.array([D.min(), ((bb[0] + bb[2]) - (ba[0] + ba[2])) / 2, ((bb[1] + bb[3]) - (ba[1] + ba[3])) / 2,
                     np.clip(ho, -3, 1), np.clip(vo, -3, 1), np.log(max(wa, ha, 0.02)), np.log(max(wb, hb, 0.02)),
                     min(cross, 3), np.linalg.norm(a.prims[-1].pts[-1] - b.prims[0].pts[0])])


def pair_logps(es: ExprSummary, pair_clf):
    """-> (log P(merge), log P(split)) for consecutive strokes k, k+1."""
    n = len(es.strokes)
    lm, ls = np.zeros(max(n - 1, 0)), np.zeros(max(n - 1, 0))
    ks = [k for k in range(n - 1) if es.strokes[k] is not None and es.strokes[k + 1] is not None]
    if pair_clf is None or not ks:
        return lm, ls
    lp = pair_clf.log_posterior(np.array([pair_features(es, k, k + 1) for k in ks]))
    im, isp = pair_clf.classes.index("merge"), pair_clf.classes.index("split")
    lm[ks], ls[ks] = np.maximum(lp[:, im], -30.0), np.maximum(lp[:, isp], -30.0)
    return lm, ls


def score_groups(es: ExprSummary, clf: GaussianMixtureClassifier, cfg: SegmenterConfig):
    groups = candidate_groups(es, MAX_GROUP, cfg.gap)
    if not groups:
        return [], None, None
    X = np.array([symbol_features(es, g) for g in groups])
    lp = clf.log_posterior(X)
    j = clf.classes.index(JUNK)
    log_sym = np.log1p(-np.minimum(np.exp(lp[:, j]), 1 - 1e-12))
    lp_cls = lp.copy()
    lp_cls[:, j] = -np.inf
    lp_cls = lp_cls - log_sym[:, None]                 # P(class | symbol, g)
    return groups, log_sym, lp_cls


def segment(es: ExprSummary, clf: GaussianMixtureClassifier, cfg: SegmenterConfig = SegmenterConfig(),
            pair_clf=None):
    """-> list of (score, [SymHyp...], unexplained stroke list), best first."""
    n = len(es.strokes)
    lm, ls = pair_logps(es, pair_clf)
    cm = np.concatenate([[0.0], np.cumsum(lm)])
    groups, log_sym, lp_cls = score_groups(es, clf, cfg)
    by_end = {}
    for gi, g in enumerate(groups):
        by_end.setdefault(g[-1] + 1, []).append(gi)
    best = [[] for _ in range(n + 1)]
    best[0] = [(0.0, None)]
    for j in range(1, n + 1):
        cand = []
        if es.strokes[j - 1] is None:                     # empty trace: free skip
            cand = [(s, (j - 1, r, None)) for r, (s, _) in enumerate(best[j - 1])]
        else:
            for r, (s, _) in enumerate(best[j - 1]):
                cand.append((s + cfg.unexplained + (cfg.w_pair * ls[j - 1] if j < n else 0.0), (j - 1, r, -1)))
            for gi in by_end.get(j, ()):
                i = groups[gi][0]
                sc = log_sym[gi] + cfg.bias[len(groups[gi]) - 1]
                sc += cfg.w_pair * ((cm[j - 1] - cm[i]) + (ls[j - 1] if j < n else 0.0))
                for r, (s, _) in enumerate(best[i]):
                    cand.append((s + sc, (i, r, gi)))
        cand.sort(key=lambda c: -c[0])
        best[j] = cand[:cfg.top_k]
    out = []
    for r in range(len(best[n])):
        score = best[n][r][0]
        syms, unexpl, j, rr = [], [], n, r
        while j > 0:
            i, r2, gi = best[j][rr][1]
            if gi == -1:
                unexpl.append(j - 1)
            elif gi is not None:
                order = np.argsort(-lp_cls[gi])[:cfg.alt_k]
                alts = tuple((clf.classes[k], float(lp_cls[gi, k])) for k in order)
                syms.append(SymHyp(0, groups[gi], alts[0][0], alts[0][1], group_bbox(es, groups[gi]), alts,
                                   float(log_sym[gi])))
            j, rr = i, r2
        syms.reverse()
        for k, s in enumerate(syms):
            s.sid = k
        out.append((float(score), syms, sorted(unexpl)))
    return out
