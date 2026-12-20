"""Segment: gamma(t) = (1-t) A + t B.  Constant speed |B-A|; exact everything."""
from __future__ import annotations

import numpy as np

from ..core.backend import backend_of, to_numpy
from .curve import CurveBase, _pkey, _pt
from .radius import ConstantRadius, RadiusFunction


class Segment(CurveBase):
    constant_speed = True

    def __init__(self, A, B, radius: RadiusFunction | None = None):
        self.A, self.B = _pt(A), _pt(B)
        self.radius = radius or ConstantRadius(0.0)

    def _param_tensors(self):
        return (self.A, self.B)

    def centerline(self, t):
        Bk = backend_of(t, self.A, self.B)
        t = Bk.asarray(t)[..., None]
        return (1 - t) * Bk.asarray(self.A) + t * Bk.asarray(self.B)

    def derivative(self, t, order: int = 1):
        Bk = backend_of(t, self.A, self.B)
        t = Bk.asarray(t)[..., None]
        d = Bk.asarray(self.B) - Bk.asarray(self.A)
        return (t * 0 + d) if order == 1 else t * 0 * d

    def curvature(self, t):
        return np.zeros(np.shape(to_numpy(t)))

    def length(self):
        return float(np.linalg.norm(to_numpy(self.B) - to_numpy(self.A)))

    def arc_length(self, t):
        return float(t) * self.length()

    def inverse_arc_length(self, s):
        L = self.length()
        return float(s) / L if L > 0 else 0.0

    def project(self, point):
        A, B = to_numpy(self.A), to_numpy(self.B)
        d = B - A
        den = float(d @ d)
        t = 0.0 if den == 0 else float(np.clip((np.asarray(point, float) - A) @ d / den, 0, 1))
        return t, float(np.linalg.norm(A + t * d - np.asarray(point, float)))

    def bounds(self):
        A, B = to_numpy(self.A), to_numpy(self.B)
        r = float(np.max(to_numpy(self.radius(np.linspace(0, 1, 33)))))
        return (min(A[0], B[0]) - r, min(A[1], B[1]) - r, max(A[0], B[0]) + r, max(A[1], B[1]) + r)

    def canonical_key(self):
        return ("Segment", _pkey(self.A), _pkey(self.B), self.radius.key())

    def n_params(self):
        return 4 + self.radius.n_params()
