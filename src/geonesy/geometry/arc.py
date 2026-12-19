"""Circular arc: gamma(t) = C + R [cos(th0 + t dth), sin(th0 + t dth)].

R  : curvature radius of the centerline (>0) – NOT the stroke radius r(t).
dth: signed sweep (radians); |dth| may exceed 2*pi (multiple turns).
Constant speed R|dth|.  dth == 0 is a degenerate zero-length arc.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.backend import backend_of, fkey, to_numpy
from .curve import CurveBase, _pkey, _pt
from .radius import ConstantRadius, RadiusFunction


class Arc(CurveBase):
    constant_speed = True

    def __init__(self, C, R, theta0, dtheta, radius: RadiusFunction | None = None):
        self.C = _pt(C)
        self.R, self.theta0, self.dtheta = R, theta0, dtheta
        if float(to_numpy(R)) < 0:
            raise ValueError("curvature radius R must be >= 0")
        self.radius = radius or ConstantRadius(0.0)

    def _param_tensors(self):
        return (self.C, self.R, self.theta0, self.dtheta)

    def centerline(self, t):
        B = backend_of(t, *self._param_tensors())
        t = B.asarray(t)
        ang = B.asarray(self.theta0) + t * B.asarray(self.dtheta)
        C = B.asarray(self.C)
        return B.stack([C[0] + self.R * B.cos(ang), C[1] + self.R * B.sin(ang)], axis=-1)

    def derivative(self, t, order: int = 1):
        B = backend_of(t, *self._param_tensors())
        t = B.asarray(t)
        ang = B.asarray(self.theta0) + t * B.asarray(self.dtheta)
        w = self.dtheta
        if order == 1:
            return B.stack([-self.R * w * B.sin(ang), self.R * w * B.cos(ang)], axis=-1)
        if order == 2:
            return B.stack([-self.R * w * w * B.cos(ang), -self.R * w * w * B.sin(ang)], axis=-1)
        raise NotImplementedError

    def curvature(self, t):
        R, w = float(to_numpy(self.R)), float(to_numpy(self.dtheta))
        k = 0.0 if R == 0 or w == 0 else math.copysign(1.0 / R, w)
        return np.full(np.shape(to_numpy(t)), k)

    def length(self):
        return float(abs(to_numpy(self.R) * to_numpy(self.dtheta)))

    def arc_length(self, t):
        return float(t) * self.length()

    def inverse_arc_length(self, s):
        L = self.length()
        return float(s) / L if L > 0 else 0.0

    def bounds(self):
        C, R = to_numpy(self.C), float(to_numpy(self.R))
        a0, d = float(to_numpy(self.theta0)), float(to_numpy(self.dtheta))
        angs = [a0, a0 + d]
        lo, hi = min(a0, a0 + d), max(a0, a0 + d)
        k = math.ceil(lo / (math.pi / 2))
        while k * math.pi / 2 <= hi and len(angs) < 8:
            angs.append(k * math.pi / 2)
            k += 1
        xs = [C[0] + R * math.cos(a) for a in angs]
        ys = [C[1] + R * math.sin(a) for a in angs]
        r = float(np.max(to_numpy(self.radius(np.linspace(0, 1, 33)))))
        return (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)

    def canonical_key(self):
        return ("Arc", _pkey(self.C), fkey(self.R), fkey(self.theta0), fkey(self.dtheta), self.radius.key())

    def n_params(self):
        return 5 + self.radius.n_params()
