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
    if thresh is None:                                  # Otsu's threshold (maximal between-class variance)
        hist, edges = np.histogram(g, bins=256)
        p = hist / max(hist.sum(), 1)
        mids = (edges[1:] + edges[:-1]) / 2
        w0 = np.cumsum(p)
        m0 = np.cumsum(p * mids)
        mt = m0[-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            var = (mt * w0 - m0) ** 2 / (w0 * (1 - w0))
        thresh = mids[int(np.nanargmax(var))]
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
    return out


def _dir(p, at_end: bool, k: int = 6):
    """Outgoing unit direction at an end of polyline p."""
    a, b = (p[-1], p[max(0, len(p) - 1 - k)]) if at_end else (p[0], p[min(len(p) - 1, k)])
    d = a - b
    n = np.linalg.norm(d)
    return d / n if n > 0 else np.zeros(2)


def merge_paths(paths: list, spur: float = 6.0, gap: float = 3.0, max_turn_deg: float = 50.0) -> list:
    """Heuristic stroke recovery: drop short spurs that hang off a junction and
    greedily join path ends that meet (<= gap px) with a small turning angle
    (good continuation).  Purely geometric; no learning."""
    paths = [p for p in paths]
    def plen(p): return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0
    ends = lambda p: (p[0], p[-1])
    # spur removal: short path with at least one end touching another path
    keep = []
    for i, p in enumerate(paths):
        if 0 < plen(p) < spur:
            touch = any(j != i and min(np.linalg.norm(q - e, axis=1).min() for e in ends(p)) <= gap and plen(q) >= spur
                        for j, q in enumerate(paths))
            if touch:
                continue
        keep.append(p)
    paths = keep
    cos_min = np.cos(np.deg2rad(max_turn_deg))
    while True:
        best = None
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                if len(paths[i]) < 2 or len(paths[j]) < 2:
                    continue
                for ei in (0, 1):
                    for ej in (0, 1):
                        a = paths[i][-1] if ei else paths[i][0]
                        b = paths[j][-1] if ej else paths[j][0]
                        if np.linalg.norm(a - b) > gap:
                            continue
                        c = float(_dir(paths[i], bool(ei)) @ -_dir(paths[j], bool(ej)))   # continuation alignment
                        if c >= cos_min and (best is None or c > best[0]):
                            best = (c, i, j, ei, ej)
        if best is None:
            break
        _, i, j, ei, ej = best
        pi = paths[i] if ei else paths[i][::-1]
        pj = paths[j][::-1] if ej else paths[j]
        merged = np.vstack([pi, pj])
        paths = [p for k, p in enumerate(paths) if k not in (i, j)] + [merged]
    paths.sort(key=lambda s: (s[:, 0].min(), s[:, 1].min()))
    return paths


def image_to_ink(gray: np.ndarray) -> InkInput:
    strokes = merge_paths(trace(thin(binarize(gray))))
    return InkInput(strokes=strokes, trace_ids=tuple(str(i) for i in range(len(strokes))), times=None)
