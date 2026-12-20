"""Exact operations on primitive summaries (Dot / Segment / Arc / cubic Bezier).

``slice_prim`` is the true Slice operator on the primitive *parameters* (no
refit): Segment -> sub-segment, Arc -> sub-arc of the same circle, Bezier ->
de Casteljau/blossom sub-curve.  The point set of the union of the slices is
identical to the point set of the parent (up to float rounding).

``prim_nodes`` returns Gauss-Legendre quadrature nodes whose sub-intervals are
cut at the critical points of x', y' and at inflections, so that line
integrals of smooth functions are additive under Slice to ~1e-9.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..recognition.summary import K_SAMPLES, ExprSummary, PrimSummary, StrokeSummary

DOT, SEG, ARC, BEZ = 0, 1, 2, 3
_GX, _GW = np.polynomial.legendre.leggauss(8)
_GX, _GW = (_GX + 1) / 2, _GW / 2            # on [0, 1]


def ev(kind: int, params, t):
    """position, d/dt, d2/dt2 at parameters t in [0,1] -> three (n,2) arrays."""
    t = np.atleast_1d(np.asarray(t, float))[:, None]
    if kind == SEG:
        A, B = np.asarray(params[0], float)[:2], np.asarray(params[1], float)[:2]
        return A + t * (B - A), np.repeat((B - A)[None], len(t), 0), np.zeros((len(t), 2))
    if kind == ARC:
        C, R, t0, dth = np.asarray(params[0], float)[:2], float(params[1]), float(params[2]), float(params[3])
        a = t0 + t * dth
        cs = np.concatenate([np.cos(a), np.sin(a)], 1)
        return C + R * cs, R * dth * np.concatenate([-np.sin(a), np.cos(a)], 1), -R * dth * dth * cs
    if kind == BEZ:
        P = np.asarray(params[0], float)[:, :2]
        u = 1 - t
        p = u ** 3 * P[0] + 3 * t * u * u * P[1] + 3 * t * t * u * P[2] + t ** 3 * P[3]
        d = 3 * (u * u * (P[1] - P[0]) + 2 * t * u * (P[2] - P[1]) + t * t * (P[3] - P[2]))
        dd = 6 * (u * (P[2] - 2 * P[1] + P[0]) + t * (P[3] - 2 * P[2] + P[1]))
        return p, d, dd
    c = np.asarray(params[0], float)[:2]
    return np.repeat(c[None], len(t), 0), np.zeros((len(t), 2)), np.zeros((len(t), 2))


def _bez_coef(P):
    """B'(t) = a t^2 + b t + c."""
    d0, d1, d2 = 3 * (P[1] - P[0]), 3 * (P[2] - P[1]), 3 * (P[3] - P[2])
    return d0 - 2 * d1 + d2, 2 * (d1 - d0), d0


def _roots01(coefs, eps=1e-9):
    coefs = np.trim_zeros(np.asarray(coefs, float), "f")
    if len(coefs) < 2:
        return []
    r = np.roots(coefs)
    r = r[np.abs(r.imag) < 1e-12].real
    return [float(x) for x in r if eps < x < 1 - eps]


def critical_params(kind: int, params):
    """-> (x-critical, y-critical, inflection) parameter lists in (0,1)."""
    if kind == ARC:
        t0, dth = float(params[2]), float(params[3])
        if abs(dth) < 1e-12:
            return [], [], []
        lo, hi = min(t0, t0 + dth), max(t0, t0 + dth)
        def hits(off):                       # angles off + k*pi strictly inside
            k = np.arange(np.ceil((lo - off) / np.pi), np.floor((hi - off) / np.pi) + 1)
            a = off + k * np.pi
            return [float(x) for x in (a - t0) / dth if 1e-9 < x < 1 - 1e-9]
        return hits(0.0), hits(np.pi / 2), []          # x' = 0 at angle k*pi; y' = 0 at pi/2 + k*pi
    if kind == BEZ:
        P = np.asarray(params[0], float)[:, :2]
        a, b, c = _bez_coef(P)
        cr = lambda u, v: u[0] * v[1] - u[1] * v[0]
        return (_roots01([a[0], b[0], c[0]]), _roots01([a[1], b[1], c[1]]),
                _roots01([-cr(a, b), 2 * cr(c, a), cr(c, b)]))
    return [], [], []


def prim_length(kind: int, params, a=0.0, b=1.0) -> float:
    if kind == SEG:
        return float(np.linalg.norm(np.asarray(params[1], float)[:2] - np.asarray(params[0], float)[:2]) * (b - a))
    if kind == ARC:
        return float(abs(params[1] * params[3]) * (b - a))
    if kind == BEZ:
        tot = 0.0
        ed = np.linspace(a, b, 5)
        for lo, hi in zip(ed[:-1], ed[1:]):
            _, d, _ = ev(kind, params, lo + (hi - lo) * _GX)
            tot += float((np.linalg.norm(d, axis=1) * _GW).sum() * (hi - lo))
        return tot
    return 0.0


def make_prim(kind: int, params, rms: float = 0.0) -> PrimSummary:
    """Summary of a primitive given by exact parameters (same conventions as
    recognition.summary: K arc-length-uniform samples, length, signed turning)."""
    if kind == BEZ:
        tt = np.linspace(0, 1, 129)
        p, _, _ = ev(kind, params, tt)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        ts = np.interp(np.linspace(0, cum[-1], K_SAMPLES), cum, tt) if cum[-1] > 0 else np.linspace(0, 1, K_SAMPLES)
        pts = ev(kind, params, ts)[0]
        d = np.diff(ev(kind, params, np.linspace(0, 1, 33))[0], axis=0)
        ang = np.arctan2(d[:, 1], d[:, 0])
        turning = float(np.sum((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi))
    else:
        pts = ev(kind, params, np.linspace(0, 1, K_SAMPLES))[0]
        turning = float(params[3]) if kind == ARC else 0.0
    return PrimSummary(kind, pts, prim_length(kind, params), turning, rms, tuple(params))


def slice_params(kind: int, params, a: float, b: float):
    if kind == SEG:
        p = ev(kind, params, [a, b])[0]
        return (p[0], p[1])
    if kind == ARC:
        return (params[0], params[1], float(params[2]) + a * float(params[3]), (b - a) * float(params[3]))
    if kind == BEZ:
        P = np.asarray(params[0], float)[:, :2]
        def blossom(u, v, w):
            q = [(1 - u) * P[i] + u * P[i + 1] for i in range(3)]
            r = [(1 - v) * q[i] + v * q[i + 1] for i in range(2)]
            return (1 - w) * r[0] + w * r[1]
        return (np.stack([blossom(a, a, a), blossom(a, a, b), blossom(a, b, b), blossom(b, b, b)]),)
    return params


def slice_prim(p: PrimSummary, a: float, b: float) -> PrimSummary:
    return make_prim(p.kind, slice_params(p.kind, p.params, a, b), p.rms)


def reverse_params(kind: int, params):
    if kind == SEG:
        return (params[1], params[0])
    if kind == ARC:
        return (params[0], params[1], float(params[2]) + float(params[3]), -float(params[3]))
    if kind == BEZ:
        return (np.asarray(params[0])[::-1].copy(),)
    return params


def reverse_prim(p: PrimSummary) -> PrimSummary:
    return PrimSummary(p.kind, p.pts[::-1].copy(), p.length, -p.turning, p.rms, reverse_params(p.kind, p.params))


def arclen_to_param(kind: int, params, fracs):
    """parameters at given arc-length fractions (identity for Segment/Arc)."""
    fracs = np.asarray(fracs, float)
    if kind != BEZ:
        return fracs
    tt = np.linspace(0, 1, 257)
    p = ev(kind, params, tt)[0]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.interp(fracs * cum[-1], cum, tt)


def exact_bbox(kind: int, params):
    xc, yc, _ = critical_params(kind, params)
    p = ev(kind, params, [0.0, 1.0] + xc + yc)[0]
    return (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())


def dense(kind: int, params, n: int = 17) -> np.ndarray:
    return ev(kind, params, np.linspace(0, 1, n))[0]


@dataclass
class PrimNodes:
    kind: int
    X: np.ndarray          # (n,2) quadrature nodes
    w: np.ndarray          # ds weights
    phi: np.ndarray        # tangent angle
    kap: np.ndarray        # signed curvature
    absturn: float         # int |kappa| ds  (exact: pieces between inflections)
    tvx: float             # int |dx|
    tvy: float             # int |dy|
    length: float
    bbox: tuple
    ends: np.ndarray       # (2,2) end points
    tout: np.ndarray       # (2,2) unit tangents pointing from each end INTO the primitive
    poly: np.ndarray       # (17,2) dense polyline


def prim_nodes(kind: int, params, h: float = 0.25) -> PrimNodes:
    """h: max sub-interval length relative to the primitive's own extent."""
    if kind == DOT:
        c = np.asarray(params[0], float)[:2]
        z = np.zeros(0)
        return PrimNodes(kind, np.zeros((0, 2)), z, z, z, 0.0, 0.0, 0.0, 0.0, (c[0], c[1], c[0], c[1]),
                         np.stack([c, c]), np.zeros((2, 2)), np.repeat(c[None], 2, 0))
    xc, yc, infl = critical_params(kind, params)
    bb = exact_bbox(kind, params)
    L = prim_length(kind, params)
    ext = max(bb[2] - bb[0], bb[3] - bb[1], 1e-9)
    m = int(min(max(np.ceil(L / (h * ext)), 1), 64))
    xy_br = sorted(set([0.0, 1.0] + xc + yc))
    in_br = sorted(set([0.0, 1.0] + infl))
    br = np.array(sorted(set(xy_br + in_br + list(np.linspace(0, 1, m + 1)))))
    lo, hi = br[:-1], br[1:]
    t = (lo[:, None] + (hi - lo)[:, None] * _GX[None]).ravel()
    p, d, dd = ev(kind, params, t)
    sp = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    w = (np.repeat(hi - lo, len(_GX)) * np.tile(_GW, len(lo))) * sp
    kap = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / np.maximum(sp, 1e-9) ** 3
    # |turning| = sum over inflection-free pieces of |delta phi| (tangent angle is
    # monotone there); phi is unwrapped along a fine sample of the hodograph.
    absturn = 0.0
    if kind == ARC:
        absturn = abs(float(params[3]))
    elif kind == BEZ:
        for a_, b_ in zip(in_br[:-1], in_br[1:]):
            dd_ = ev(kind, params, np.linspace(a_, b_, 65))[1]
            dd_ = dd_[np.linalg.norm(dd_, axis=1) > 1e-12]
            if len(dd_) > 1:
                an = np.arctan2(dd_[:, 1], dd_[:, 0])
                absturn += abs(float(np.sum((np.diff(an) + np.pi) % (2 * np.pi) - np.pi)))
    q = ev(kind, params, xy_br)[0]
    tv = np.abs(np.diff(q, axis=0)).sum(0)
    e, de, dde = ev(kind, params, [0.0, 1.0])
    tout = np.zeros((2, 2))
    for i, sgn in ((0, 1.0), (1, -1.0)):
        v = de[i] if np.linalg.norm(de[i]) > 1e-12 else dde[i] * (1 if i == 0 else -1)
        if np.linalg.norm(v) < 1e-12:
            v = e[1] - e[0]
        tout[i] = sgn * v / max(np.linalg.norm(v), 1e-300)
    return PrimNodes(kind, p, w, np.arctan2(d[:, 1], d[:, 0]), kap, absturn, float(tv[0]), float(tv[1]), float(w.sum()), bb, e,
                     tout, dense(kind, params))


def stroke_from_prims(prims, like: StrokeSummary | None = None) -> StrokeSummary:
    allp = np.concatenate([q.pts for q in prims])
    return StrokeSummary(list(prims), (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()),
                         like.cost if like else 0.0, like.n_raw if like else 0, like.max_err if like else 0.0)


def dense_points(es: ExprSummary, idx=None, n: int = 17) -> np.ndarray:
    """Dense sample of the centerline geometry (expression units)."""
    out = []
    for i in (range(len(es.strokes)) if idx is None else idx):
        s = es.strokes[i]
        if s is None:
            continue
        for p in s.prims:
            out.append(dense(p.kind, p.params, n) if p.kind else np.asarray(p.params[0], float)[None, :2])
    return np.concatenate(out) if out else np.zeros((0, 2))
