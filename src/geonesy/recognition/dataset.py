"""Supervised symbol / junk examples from annotated training expressions."""
from __future__ import annotations

import numpy as np

from ..data.inkml import read_annotated
from .features import symbol_features
from .summary import ExprSummary, group_bbox
from .symbols import JUNK

MAX_GROUP = 4


def gt_groups(ann, es: ExprSummary):
    """Ground-truth symbols as (label, sorted stroke indices) – skips symbols
    with missing / unknown / empty traces (reported by the caller)."""
    idx = {t: i for i, t in enumerate(ann.ink.trace_ids)}
    out = []
    for s in ann.symbols:
        ii = sorted(idx[t] for t in s.trace_ids if t in idx)
        ii = [i for i in ii if es.strokes[i] is not None]
        if ii and len(ii) == len(s.trace_ids):
            out.append((s.label, tuple(ii), s.href))
    return out


def near(es: ExprSummary, idx, gap: float = 0.6) -> bool:
    """Spatial gate for a multi-stroke hypothesis: every stroke must be within
    ``gap`` units (bbox distance) of the union of the previous ones."""
    bs = [es.strokes[i].bbox for i in idx]
    cur = bs[0]
    for b in bs[1:]:
        dx = max(b[0] - cur[2], cur[0] - b[2], 0.0)
        dy = max(b[1] - cur[3], cur[1] - b[3], 0.0)
        if max(dx, dy) > gap:
            return False
        cur = (min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3]))
    return True


def candidate_groups(es: ExprSummary, max_group: int = MAX_GROUP, gap: float = 0.6):
    """Time-contiguous stroke groups of size <= max_group passing the gate."""
    n = len(es.strokes)
    out = []
    for i in range(n):
        if es.strokes[i] is None:
            continue
        for k in range(1, max_group + 1):
            idx = tuple(range(i, i + k))
            if i + k > n or any(es.strokes[j] is None for j in idx):
                break
            if k > 1 and not near(es, idx, gap):
                continue
            out.append(idx)
    return out


def build_examples(items, summaries, with_junk: bool = True, junk_per_expr: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, y, meta = [], [], []
    skipped = 0
    for k, (it, es) in enumerate(zip(items, summaries)):
        if isinstance(es, Exception):
            skipped += 1
            continue
        ann = read_annotated(it.inkml)
        groups = gt_groups(ann, es)
        gset = {g[1] for g in groups}
        for lab, idx, _ in groups:
            X.append(symbol_features(es, idx)); y.append(lab); meta.append((k, idx))
        if with_junk:
            neg = [g for g in candidate_groups(es) if g not in gset]
            if neg:
                for j in rng.choice(len(neg), min(junk_per_expr, len(neg)), replace=False):
                    X.append(symbol_features(es, neg[j])); y.append(JUNK); meta.append((k, neg[j]))
    return np.array(X), y, meta, skipped
