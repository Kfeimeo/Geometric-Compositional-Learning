"""Corner canonicalisation of the stroke level (hypothesis added after the first v0.2 round):

    "segment automatically at turning points; every resulting piece is smooth (tangent-continuous)".

The writer's pen-lifts are replaced by a segmentation that is a function of the geometry alone:
  1. SPLIT every stroke between two consecutive primitives whose tangents differ by more than `angle` degrees;
  2. (optional) JOIN two pieces whose end points coincide (<= tol units), whose tangents are continuous
     (<= `join_angle` degrees) and that are each other's best smooth continuation, reversing a piece when necessary.
  3. (optional, +dir) give every piece a CANONICAL DIRECTION that depends on its geometry only;
  4. (optional, +xorder) put the pieces in a CANONICAL ORDER (left edge, then top edge) instead of writing order.
Primitives are never re-fitted, so the centerline point set is unchanged exactly.  The expression unit is kept.
`members[new] = original stroke indices`, as in perturb.Variant."""
from __future__ import annotations
import re
import numpy as np
from . import geom as G
from .perturb import Variant, _mk


def _tan(p, end):
    """unit travel direction at the start (end=0) or end (end=1) of a primitive."""
    _, d1, _ = G.ev(p.kind, p.params, np.array([float(end)]))
    v = np.asarray(d1, float).reshape(-1)[:2]
    n = np.linalg.norm(v)
    if n < 1e-12:                                      # degenerate Bezier handle: fall back to the chord of the samples
        v = (p.pts[1] - p.pts[0]) if end == 0 else (p.pts[-1] - p.pts[-2]); n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def _ang(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def parse(spec: str):
    """'corner45[+join][+dir][+xorder]' -> (angle, join, dir, xorder)."""
    m = re.match(r"corner(\d+)((?:\+(?:join|dir|xorder))*)$", spec)
    opts = set(m.group(2).split("+")) - {""}
    return float(m.group(1)), "join" in opts, "dir" in opts, "xorder" in opts


def _flip(prims) -> bool:
    """True when a chain of primitives runs against its canonical direction, which depends on geometry only:
    open chains run along +x (or +y when mostly vertical), nearly closed chains run with positive signed area.
    The start point of a closed loop stays the writer's."""
    pts = np.concatenate([p.pts for p in prims])
    d = pts[-1] - pts[0]
    L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    if np.linalg.norm(d) < 0.25 * L:
        return float(np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1])) < 0
    return bool(d[0] < 0) if abs(d[0]) >= abs(d[1]) else bool(d[1] < 0)


def _canonical_direction(prims):
    return [G.reverse_prim(p) for p in reversed(prims)] if _flip(prims) else prims


def corner_canonical(es, angle: float = 45.0, join: bool = False, tol: float = 0.03, join_angle: float = 30.0,
                     direction: bool = False, xorder: bool = False) -> Variant:
    pieces = []                                        # [prims, members, order key]
    for i, s in enumerate(es.strokes):
        if s is None:
            pieces.append([None, (i,), (i, 0)]); continue
        cur, k = [s.prims[0]], 0
        for a, b in zip(s.prims[:-1], s.prims[1:]):
            if a.kind != G.DOT and b.kind != G.DOT and _ang(_tan(a, 1), _tan(b, 0)) > angle:
                pieces.append([cur, (i,), (i, k)]); cur, k = [b], k + 1
            else:
                cur.append(b)
        pieces.append([cur, (i,), (i, k)])
        if direction and k and not all(p.kind == G.DOT for p in s.prims) and _flip(s.prims):
            for pc in pieces[-(k + 1):]:               # pieces of one stroke are listed along its canonical direction
                pc[2] = (i, k - pc[2][1])
    n_split = len(pieces) - len(es.strokes)
    n_join = 0
    if join:
        changed = True
        while changed:
            changed = False
            ends = []                                  # (piece, end 0/1, xy, outward-continuation direction)
            for pi, (pr, _, _) in enumerate(pieces):
                if pr is None or all(p.kind == G.DOT for p in pr):
                    continue
                ends.append((pi, 0, pr[0].pts[0], -_tan(pr[0], 0)))
                ends.append((pi, 1, pr[-1].pts[-1], _tan(pr[-1], 1)))
            XY = np.array([e[2] for e in ends]) if ends else np.zeros((0, 2))
            def best(a):
                """nearest end of another piece that continues a smoothly (distance first, then angle)."""
                c = [(float(np.linalg.norm(XY[a] - XY[b])), _ang(ends[a][3], -ends[b][3]), b) for b in range(len(ends))
                     if ends[b][0] != ends[a][0] and np.linalg.norm(XY[a] - XY[b]) <= tol and _ang(ends[a][3], -ends[b][3]) <= join_angle]
                return min(c)[2] if c else None
            for a in range(len(ends)):
                b = best(a)
                if b is None or best(b) != a:          # mutual best smooth continuation
                    continue
                pa, ea, _, da = ends[a]; pb, eb, _, db = ends[b]
                A, B = pieces[pa], pieces[pb]
                pra = A[0] if ea == 1 else [G.reverse_prim(p) for p in reversed(A[0])]
                prb = B[0] if eb == 0 else [G.reverse_prim(p) for p in reversed(B[0])]
                pieces[pa] = [pra + prb, tuple(sorted(set(A[1]) | set(B[1]))), min(A[2], B[2])]
                del pieces[pb]
                n_join += 1; changed = True
                break
    pieces.sort(key=lambda x: x[2])
    if direction:                                      # 3. canonical direction: a function of the piece geometry
        for pc in pieces:
            if pc[0] is not None and not all(p.kind == G.DOT for p in pc[0]):
                pc[0] = _canonical_direction(pc[0])
    if xorder:                                         # 4. canonical order: left edge, then top edge (stable)
        def key(pc):
            if pc[0] is None:
                return (np.inf, np.inf)
            pts = np.concatenate([p.pts for p in pc[0]])
            return (round(float(pts[:, 0].min()), 6), round(float(pts[:, 1].min()), 6))
        pieces.sort(key=key)
    strokes, mem = [], []
    for pr, m, key in pieces:
        if pr is None:
            strokes.append(None)
        else:
            strokes.append(G.stroke_from_prims(pr, es.strokes[key[0]]))
        mem.append(m)
    name = f"corner{angle:g}" + "+join" * join + "+dir" * direction + "+xorder" * xorder
    return _mk(es, strokes, mem, name, True, "summary", n_split=n_split, n_join=n_join)


def canonical(es, spec: str) -> Variant:
    a, j, d, x = parse(spec)
    return corner_canonical(es, a, j, direction=d, xorder=x)
