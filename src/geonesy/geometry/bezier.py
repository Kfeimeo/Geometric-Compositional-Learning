"""Bezier curve of degree n >= 1: gamma(t) = sum_i B_i^n(t) P_i.

Evaluated with de Casteljau (stable, differentiable).  Not constant speed;
length uses Gauss-Legendre quadrature (rel. err < 1e-9 for regular curves).
"""
from __future__ import annotations

import numpy as np

from ..core.backend import backend_of, fkey, is_torch, to_numpy
from . import generic
from .curve import CurveBase
from .radius import ConstantRadius, RadiusFunction, _de_casteljau_split, bernstein_slice


class Bezier(CurveBase):
    def __init__(self, control_points, radius: RadiusFunction | None = None):
        P = control_points
        if not is_torch(P):
            P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[1] != 2 or P.shape[0] < 2:
            raise ValueError("control_points must have shape (n+1>=2, 2)")
        self.P = P
        self.radius = radius or ConstantRadius(0.0)

    @property
    def degree(self) -> int:
        return self.P.shape[0] - 1

    def _param_tensors(self):
        return (self.P,)

    def centerline(self, t):
        B = backend_of(t, self.P)
        t = B.asarray(t)[..., None]
        P = B.asarray(self.P)
        pts = [P[i] + t * 0 for i in range(P.shape[0])]
        while len(pts) > 1:
            pts = [(1 - t) * pts[i] + t * pts[i + 1] for i in range(len(pts) - 1)]
        return pts[0]

    def derivative(self, t, order: int = 1):
        B = backend_of(t, self.P)
        P = B.asarray(self.P)
        n = self.degree
        for k in range(order):
            if P.shape[0] < 2:
                tt = B.asarray(t)[..., None]
                return tt * 0 * P[0]
            P = (P[1:] - P[:-1]) * (n - k)
        tt = B.asarray(t)[..., None]
        pts = [P[i] + tt * 0 for i in range(P.shape[0])]
        while len(pts) > 1:
            pts = [(1 - tt) * pts[i] + tt * pts[i + 1] for i in range(len(pts) - 1)]
        return pts[0]

    def length(self):
        return generic.partial_length(self, 0.0, 1.0)

    def subdivide(self, t: float) -> tuple["Bezier", "Bezier"]:
        """de Casteljau subdivision (exact up to float rounding)."""
        P = to_numpy(self.P)
        l, r = _de_casteljau_split([P[i] for i in range(len(P))], float(t))
        return (Bezier(np.array(l), self.radius.slice(0.0, t) if t > 0 else self.radius.slice(0.0, 0.0)),
                Bezier(np.array(r), self.radius.slice(t, 1.0) if t < 1 else self.radius.slice(1.0, 1.0)))

    def restricted(self, a: float, b: float) -> "Bezier":
        P = to_numpy(self.P)
        q = bernstein_slice([P[i] for i in range(len(P))], float(a), float(b))
        return Bezier(np.array(q), self.radius.slice(a, b))

    def elevate(self) -> "Bezier":
        P = to_numpy(self.P)
        n = self.degree
        Q = np.zeros((n + 2, 2))
        Q[0], Q[-1] = P[0], P[-1]
        for i in range(1, n + 1):
            Q[i] = (i / (n + 1)) * P[i - 1] + (1 - i / (n + 1)) * P[i]
        return Bezier(Q, self.radius)

    def bounds(self):
        """Conservative: bounding box of the control polygon (convex hull)."""
        P = to_numpy(self.P)
        r = float(np.max(to_numpy(self.radius(np.linspace(0, 1, 33)))))
        return (P[:, 0].min() - r, P[:, 1].min() - r, P[:, 0].max() + r, P[:, 1].max() + r)

    def canonical_key(self):
        P = to_numpy(self.P)
        return ("Bezier", tuple((fkey(p[0]), fkey(p[1])) for p in P), self.radius.key())

    def n_params(self):
        return 2 * self.P.shape[0] + self.radius.n_params()
