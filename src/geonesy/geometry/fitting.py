"""Primitive extraction: stroke polyline -> Top-K sequences of primitives.

    P* = argmin  sum_i FitError(prim_i) + lambda * sum_i Complexity(prim_i)
    D(j) = min_{i<j, type} D(i) + FitError(type, pts[i:j]) + lambda*Complexity(type)

Design decisions (documented in docs/mathematics.md §4):
* All coordinates are first divided by a caller-supplied ``unit`` (typical
  symbol size) -> tolerances are scale free.
* FitError = L_span * (rms / sigma)^2, rms measured between observed points
  and the primitive evaluated at the SAME normalised arc-length positions
  (arc-length aligned error; upper-bounds orthogonal distance).  Weighting by
  span length L (not by sample count) makes the objective independent of the
  sampling density.
* Inside the DP all primitives interpolate the breakpoint samples, so that
  consecutive primitives are *exactly* joinable (the latent model shares the
  joint; raw observations are never modified).  Unconstrained fits (TLS line,
  algebraic circle) are provided separately.
* Each candidate keeps full provenance: stroke id, raw index interval,
  resampling map, error, complexity, confidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .arc import Arc
from .arclength import resample_polyline
from .bezier import Bezier
from .curve import Dot
from .radius import UnknownRadius
from .segment import Segment

COMPLEXITY = {"Dot": 2, "Segment": 4, "Arc": 5, "Bezier": 8}


@dataclass
class FitConfig:
    spacing: float = 0.04       # resampling step [unit]
    max_points: int = 96
    smooth: int = 1             # passes of the [1,2,1]/4 filter (0 = off)
    sigma: float = 0.025        # error scale [unit]
    lam: float = 0.5            # price of one parameter
    dot_extent: float = 0.10    # a stroke smaller than this is a Dot [unit]
    corner_deg: float = 38.0
    max_breaks: int = 7
    top_k: int = 3
    types: tuple = ("Segment", "Arc", "Bezier")


@dataclass
class PrimitiveCandidate:
    kind: str
    curve: object
    stroke_id: int
    lo: int                     # resampled index interval [lo, hi]
    hi: int
    raw_lo: float               # fractional raw-point indices (provenance)
    raw_hi: float
    rms: float                  # [unit]
    max_err: float              # [unit]
    cost: float
    complexity: int
    confidence: float

    def derivation(self) -> dict:
        return {"op": "fit", "type": self.kind, "stroke": self.stroke_id, "raw_interval": (self.raw_lo, self.raw_hi),
                "rms": self.rms, "cost": self.cost}


@dataclass
class StrokeFit:
    prims: list
    cost: float
    stroke_id: int
    n_raw: int
    resample_map: np.ndarray    # resampled index -> fractional raw index
    points: np.ndarray          # resampled, normalised points (n,2)
    breaks: tuple = ()

    @property
    def complexity(self) -> int:
        return sum(p.complexity for p in self.prims)

    @property
    def max_err(self) -> float:
        return max(p.max_err for p in self.prims)

    def curve(self):
        """The stroke as one Curve (exact Join of its primitives)."""
        from ..operators.join import Joined
        cs = [p.curve for p in self.prims]
        return cs[0] if len(cs) == 1 else Joined(cs)


# ---------------------------------------------------------------------------
def preprocess(points: np.ndarray, unit: float, origin=(0.0, 0.0), cfg: FitConfig = FitConfig()):
    """dedupe -> normalise -> light smoothing -> arc-length resampling.
    Returns (Q (n,2) normalised, map (n,) fractional raw indices)."""
    P = np.asarray(points, float)
    keep = np.ones(len(P), bool)
    if len(P) > 1:
        keep[1:] = np.any(np.diff(P, axis=0) != 0, axis=1)
    raw_idx = np.nonzero(keep)[0]
    P = (P[keep] - np.asarray(origin)) / unit
    for _ in range(cfg.smooth):
        if len(P) > 4:
            P = np.concatenate([P[:1], (P[:-2] + 2 * P[1:-1] + P[2:]) / 4, P[-1:]])
    if len(P) == 1:
        return P.copy(), raw_idx[:1].astype(float)
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    n = int(np.clip(math.ceil(L / cfg.spacing) + 1, 2, cfg.max_points))
    Q, u = resample_polyline(P, n)
    lo = np.floor(u).astype(int).clip(0, len(raw_idx) - 1)
    hi = np.minimum(lo + 1, len(raw_idx) - 1)
    rawmap = raw_idx[lo] + (u - lo) * (raw_idx[hi] - raw_idx[lo])
    return Q, rawmap


def _arcpos(Q):
    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    c = np.concatenate([[0.0], np.cumsum(d)])
    return (c / c[-1] if c[-1] > 0 else np.linspace(0, 1, len(Q))), float(c[-1])


def corner_candidates(Q: np.ndarray, cfg: FitConfig) -> list[int]:
    """Indices of corner / inflection candidates (interior only)."""
    n = len(Q)
    if n < 7:
        return []
    k = 2
    a = Q[k:-k] - Q[:-2 * k]
    b = Q[2 * k:] - Q[k:-k]
    turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))  # index i -> point i+k
    absd = np.degrees(np.abs(turn))
    cands = []
    for i in range(len(turn)):
        lo, hi = max(0, i - 2), min(len(turn), i + 3)
        if absd[i] >= cfg.corner_deg and absd[i] >= absd[lo:hi].max():
            cands.append((absd[i], i + k))
    # inflections: sign change of smoothed turning with both sides significant
    sm = np.convolve(turn, np.ones(5) / 5, mode="same")
    for i in range(3, len(sm) - 3):
        if sm[i - 1] * sm[i + 1] < 0 and abs(sm[i - 3]) > 0.12 and abs(sm[i + 3]) > 0.12:
            cands.append((20.0, i + k))
    cands.sort(reverse=True)
    out = []
    for _, i in cands:
        if 2 <= i <= n - 3 and all(abs(i - j) >= 3 for j in out):
            out.append(i)
        if len(out) >= cfg.max_breaks:
            break
    return sorted(out)


# ---- single-primitive fits (endpoint interpolating) ---------------------------
def _err(Q, pts):
    d = np.linalg.norm(Q - pts, axis=1)
    return float(np.sqrt(np.mean(d * d))), float(d.max())


def fit_segment_chord(Q, s):
    A, B = Q[0], Q[-1]
    pts = A + s[:, None] * (B - A)
    return ("Segment", (A, B)) + _err(Q, pts)


_BULGE = np.concatenate([-np.geomspace(0.02, 3.0, 28)[::-1], np.geomspace(0.02, 3.0, 28)])


def _arc_from_bulge(A, B, beta):
    """Arc through A,B with sagitta = beta * |AB|/2 (signed) -> (C,R,th0,dth)."""
    ch = B - A
    c = np.linalg.norm(ch)
    h = beta * c / 2                         # signed sagitta
    R = (c * c / 4 + h * h) / (2 * abs(h))
    nrm = np.array([-ch[1], ch[0]]) / c
    C = (A + B) / 2 + nrm * (h - math.copysign(R, h))
    th0 = math.atan2(A[1] - C[1], A[0] - C[0])
    sweep = 4 * math.atan(abs(beta))
    # orientation: bulge on +normal side means the path turns clockwise (dth<0)
    dth = -math.copysign(sweep, h)
    return C, R, th0, dth


def fit_arc_endpoints(Q, s):
    """1-D least squares over the bulge of the arc through both endpoints."""
    A, B = Q[0], Q[-1]
    ch = B - A
    c = float(np.linalg.norm(ch))
    if c < 1e-9:
        return None
    nrm = np.array([-ch[1], ch[0]]) / c
    h = _BULGE * c / 2
    R = (c * c / 4 + h * h) / (2 * np.abs(h))
    C = (A + B)[None] / 2 + nrm[None] * (h - np.copysign(R, h))[:, None]
    th0 = np.arctan2(A[1] - C[:, 1], A[0] - C[:, 0])
    dth = -np.copysign(4 * np.arctan(np.abs(_BULGE)), h)
    ang = th0[:, None] + dth[:, None] * s[None]
    X = C[:, None, 0] + R[:, None] * np.cos(ang)
    Y = C[:, None, 1] + R[:, None] * np.sin(ang)
    e = ((X - Q[None, :, 0]) ** 2 + (Y - Q[None, :, 1]) ** 2).mean(1)
    i = int(np.argmin(e))
    beta = _BULGE[i]
    # two rounds of local refinement on a log-spaced grid around the best bulge
    lo_b, hi_b = abs(beta) / 1.25, abs(beta) * 1.25
    for _ in range(4):
        bs = np.copysign(np.geomspace(lo_b, hi_b, 9), beta)
        hh = bs * c / 2
        RR = (c * c / 4 + hh * hh) / (2 * np.abs(hh))
        CC = (A + B)[None] / 2 + nrm[None] * (hh - np.copysign(RR, hh))[:, None]
        t0s = np.arctan2(A[1] - CC[:, 1], A[0] - CC[:, 0])
        dts = -np.copysign(4 * np.arctan(np.abs(bs)), hh)
        an = t0s[:, None] + dts[:, None] * s[None]
        ee = ((CC[:, None, 0] + RR[:, None] * np.cos(an) - Q[None, :, 0]) ** 2
              + (CC[:, None, 1] + RR[:, None] * np.sin(an) - Q[None, :, 1]) ** 2).mean(1)
        k = int(np.argmin(ee))
        beta = float(bs[k])
        lo_b, hi_b = abs(bs[max(k - 1, 0)]), abs(bs[min(k + 1, 8)])
    Cc, Rr, t0, dt = _arc_from_bulge(A, B, beta)
    ang = t0 + dt * s
    pts = Cc[None] + Rr * np.stack([np.cos(ang), np.sin(ang)], 1)
    return ("Arc", (Cc, Rr, t0, dt)) + _err(Q, pts)


def fit_circle_algebraic(Q):
    """Kasa algebraic circle fit (unconstrained) -> (C, R)."""
    A = np.c_[2 * Q, np.ones(len(Q))]
    b = (Q * Q).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    C = sol[:2]
    return C, float(math.sqrt(max(sol[2] + C @ C, 0.0)))


def fit_arc_closed(Q, s):
    """Near-closed span: free circle fit + unwrapped sweep; start pinned to
    the first sample by translation (end gap is reported in the error)."""
    C, R = fit_circle_algebraic(Q)
    if not (R > 1e-6):
        return None
    ang = np.unwrap(np.arctan2(Q[:, 1] - C[1], Q[:, 0] - C[0]))
    dth = float(ang[-1] - ang[0])
    if abs(dth) < math.pi:
        return None
    t0 = float(ang[0])
    C = Q[0] - R * np.array([math.cos(t0), math.sin(t0)])
    a = t0 + dth * s
    pts = C[None] + R * np.stack([np.cos(a), np.sin(a)], 1)
    return ("Arc", (C, R, t0, dth)) + _err(Q, pts)


def fit_bezier_endpoints(Q, s):
    """Cubic Bezier, endpoints fixed, interior control points by linear LSQ
    with arc-length parameters."""
    P0, P3 = Q[0], Q[-1]
    t = s
    b0, b1, b2, b3 = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
    rhs = Q - b0[:, None] * P0 - b3[:, None] * P3
    M = np.array([[b1 @ b1, b1 @ b2], [b1 @ b2, b2 @ b2]])
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    sol = np.linalg.solve(M, np.stack([b1 @ rhs, b2 @ rhs]))
    P = np.stack([P0, sol[0], sol[1], P3])
    pts = b0[:, None] * P0 + b1[:, None] * P[1] + b2[:, None] * P[2] + b3[:, None] * P3
    return ("Bezier", (P,)) + _err(Q, pts)


def fit_segment_tls(P):
    """Unconstrained orthogonal (total) least squares line -> (A, B, rms)."""
    P = np.asarray(P, float)
    m = P.mean(0)
    _, sv, vt = np.linalg.svd(P - m, full_matrices=False)
    d = vt[0]
    proj = (P - m) @ d
    A, B = m + proj.min() * d, m + proj.max() * d
    if (P[-1] - P[0]) @ d < 0:
        A, B = B, A
    rms = float(math.sqrt(max(sv[1] ** 2 / len(P), 0.0))) if len(sv) > 1 else 0.0
    return A, B, rms


def _make_curve(kind, params):
    r = UnknownRadius()
    if kind == "Segment":
        return Segment(params[0], params[1], r)
    if kind == "Arc":
        return Arc(params[0], params[1], params[2], params[3], r)
    if kind == "Bezier":
        return Bezier(params[0], r)
    return Dot(params[0], r)


def fit_span(Q, cfg: FitConfig):
    """All admissible single-primitive fits of the span Q -> list of
    (kind, params, rms, max_err, cost)."""
    s, L = _arcpos(Q)
    out = []
    chord = float(np.linalg.norm(Q[-1] - Q[0]))
    fits = []
    if "Segment" in cfg.types:
        fits.append(fit_segment_chord(Q, s))
    if "Arc" in cfg.types and len(Q) >= 4:
        fits.append(fit_arc_closed(Q, s) if chord < 0.25 * L else fit_arc_endpoints(Q, s))
    if "Bezier" in cfg.types and len(Q) >= 5:
        fits.append(fit_bezier_endpoints(Q, s))
    for f in fits:
        if f is None:
            continue
        kind, params, rms, mx = f
        cost = L * (rms / cfg.sigma) ** 2 + cfg.lam * COMPLEXITY[kind]
        out.append((kind, params, rms, mx, cost))
    return out


def extract_primitives(points, unit: float = 1.0, origin=(0.0, 0.0), stroke_id: int = 0,
                       cfg: FitConfig = FitConfig()) -> list[StrokeFit]:
    """Top-K primitive decompositions of one stroke (best first)."""
    Q, rawmap = preprocess(points, unit, origin, cfg)
    n_raw = len(points)
    ext = float(np.max(np.ptp(Q, axis=0))) if len(Q) > 1 else 0.0
    if len(Q) < 2 or ext < cfg.dot_extent:
        c = Q.mean(0)
        d = np.linalg.norm(Q - c, axis=1)
        pc = PrimitiveCandidate("Dot", Dot(c, UnknownRadius()), stroke_id, 0, len(Q) - 1, float(rawmap[0]),
                                float(rawmap[-1]), float(np.sqrt(np.mean(d * d))), float(d.max()),
                                cfg.lam * COMPLEXITY["Dot"], COMPLEXITY["Dot"], 1.0)
        return [StrokeFit([pc], pc.cost, stroke_id, n_raw, rawmap, Q)]
    nodes = [0] + corner_candidates(Q, cfg) + [len(Q) - 1]
    m = len(nodes)
    span_fits = {}
    best = [[] for _ in range(m)]       # per node: list of (cost, prev_node, prev_rank, fit)
    best[0] = [(0.0, -1, -1, None)]
    for j in range(1, m):
        cand = []
        for i in range(j):
            if not best[i]:
                continue
            fits = span_fits.setdefault((i, j), fit_span(Q[nodes[i]:nodes[j] + 1], cfg))
            for f in fits:
                for rk, (c0, *_rest) in enumerate(best[i]):
                    cand.append((c0 + f[4], i, rk, f))
        cand.sort(key=lambda c: c[0])
        best[j] = cand[:cfg.top_k]
    results = []
    for rk in range(len(best[m - 1])):
        prims, j, r = [], m - 1, rk
        total = best[j][r][0]
        while j > 0:
            _, i, r2, f = best[j][r]
            kind, params, rms, mx, cost = f
            prims.append(PrimitiveCandidate(kind, _make_curve(kind, params), stroke_id, nodes[i], nodes[j],
                                            float(rawmap[nodes[i]]), float(rawmap[nodes[j]]), rms, mx, cost,
                                            COMPLEXITY[kind], float(math.exp(-rms ** 2 / (2 * cfg.sigma ** 2)))))
            j, r = i, r2
        prims.reverse()
        results.append(StrokeFit(prims, total, stroke_id, n_raw, rawmap, Q,
                                 tuple(p.hi for p in prims[:-1])))
    return results


def expression_unit(strokes) -> tuple[float, np.ndarray]:
    """Scale-free unit for a whole expression: median over strokes of the
    larger bounding-box side (robust symbol-size proxy), and the origin."""
    sizes = [float(np.max(np.ptp(s, axis=0))) for s in strokes if len(s) > 1]
    sizes = [z for z in sizes if z > 0]
    allp = np.concatenate([s for s in strokes if len(s)]) if any(len(s) for s in strokes) else np.zeros((1, 2))
    unit = float(np.median(sizes)) if sizes else 1.0
    if not unit > 0:
        unit = 1.0
    return unit, allp.min(0)
