"""Minimal offline extension (Milestone 10): bitmap -> skeleton -> polylines.

The recovered strokes are fed to the SAME explicit pipeline as online ink.
Stroke order, direction and pen-lifts are NOT recoverable from the image: the
polylines are ordered left-to-right, which violates the time-contiguity
assumption of the online segmenter; treat results as a feasibility probe.
"""
from __future__ import annotations

import numpy as np

from ..data.inkml import InkInput


def binarize(gray: np.ndarray, thresh: float | None = None) -> np.ndarray:
    g = np.asarray(gray, float)
    if g.ndim == 3:
        g = g[..., :3].mean(-1)
    if thresh is None:
        thresh = (g.min() + g.max()) / 2
    return g < thresh                                   # ink = dark


def _nb(img):
    p = np.pad(img, 1)
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def thin(img: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang-Suen thinning (vectorised)."""
    img = img.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P = _nb(img)
            B = sum(P)
            A = sum((P[k] == 0) & (P[(k + 1) % 8] == 1) for k in range(8))
            if step == 0:
                c = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                c = (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            kill = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if kill.any():
                img[kill] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def trace(skel: np.ndarray, min_len: int = 3) -> list:
    """Skeleton pixels -> list of polylines (n,2) in (x, y); paths are cut at
    junction pixels (degree >= 3)."""
    ys, xs = np.nonzero(skel)
    pix = set(zip(ys.tolist(), xs.tolist()))
    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (y + dy, x + dx) in pix]
    deg = {p: len(nbrs(p)) for p in pix}
    used_edge = set()
    paths = []
    def walk(start, nxt):
        path = [start, nxt]
        used_edge.add(frozenset((start, nxt)))
        while deg[path[-1]] == 2:
            cand = [q for q in nbrs(path[-1]) if frozenset((path[-1], q)) not in used_edge]
            if not cand:
                break
            used_edge.add(frozenset((path[-1], cand[0])))
            path.append(cand[0])
        return path
    for p in sorted(pix):
        if deg[p] != 2:
            if deg[p] == 0:
                paths.append([p])
            for q in nbrs(p):
                if frozenset((p, q)) not in used_edge:
                    paths.append(walk(p, q))
    for p in sorted(pix):                                # closed loops without junctions
        if deg[p] == 2 and all(frozenset((p, q)) not in used_edge for q in nbrs(p)):
            paths.append(walk(p, nbrs(p)[0]))
    out = [np.array([(x, y) for y, x in path], float) for path in paths if len(path) >= min_len or len(path) == 1]
    out.sort(key=lambda s: (s[:, 0].min(), s[:, 1].min()))
    return out


def image_to_ink(gray: np.ndarray) -> InkInput:
    strokes = trace(thin(binarize(gray)))
    return InkInput(strokes=strokes, trace_ids=tuple(str(i) for i in range(len(strokes))), times=None)
