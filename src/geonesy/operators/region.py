"""Regions: point sets of the plane, distinct from Curves and Groups.

StrokeRegion(f) = S(f) = U_t Disk(gamma_f(t), r_f(t)) (implicit, via a dense
polyline of n samples: membership error <= half the sample spacing).
Union / Intersection / Difference are exact set combinators over implicit
membership; ``area`` is a Monte-Carlo-free grid estimate (approximate).
"""
from __future__ import annotations

import numpy as np

from ..core.backend import to_numpy


class Region:
    def contains(self, pts) -> np.ndarray:
        raise NotImplementedError

    def bounds(self):
        raise NotImplementedError

    def canonical_key(self) -> tuple:
        raise NotImplementedError

    def area(self, res: int = 256) -> float:
        x0, y0, x1, y1 = self.bounds()
        if x1 <= x0 or y1 <= y0:
            return 0.0
        xs = x0 + (np.arange(res) + 0.5) * (x1 - x0) / res
        ys = y0 + (np.arange(res) + 0.5) * (y1 - y0) / res
        X, Y = np.meshgrid(xs, ys)
        inside = self.contains(np.stack([X.ravel(), Y.ravel()], -1))
        return float(inside.mean() * (x1 - x0) * (y1 - y0))


class StrokeRegion(Region):
    def __init__(self, curve, n: int = 257):
        self.curve = curve
        self._s = to_numpy(curve.sample(n))

    def contains(self, pts):
        pts = np.asarray(pts, float)
        P, r = self._s[:, :2], self._s[:, 2]
        A, B = P[:-1], P[1:]
        d = B - A
        den = np.maximum((d * d).sum(-1), 1e-300)
        u = np.clip(((pts[:, None, :] - A[None]) * d[None]).sum(-1) / den[None], 0, 1)
        C = A[None] + u[..., None] * d[None]
        dist = np.linalg.norm(pts[:, None, :] - C, axis=-1)
        rr = (1 - u) * r[None, :-1] + u * r[None, 1:]
        return np.any(dist <= rr, axis=1)

    def bounds(self):
        return tuple(self.curve.bounds())

    def canonical_key(self):
        return ("Region", self.curve.canonical_key())


class _NAry(Region):
    op = "?"

    def __init__(self, *regions: Region):
        self.regions = tuple(regions)


class Union(_NAry):
    op = "Union"

    def contains(self, pts):
        out = np.zeros(len(pts), bool)
        for r in self.regions:
            out |= r.contains(pts)
        return out

    def bounds(self):
        bs = [r.bounds() for r in self.regions]
        return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))

    def canonical_key(self):
        return ("Union", tuple(sorted({repr(r.canonical_key()): r.canonical_key() for r in self.regions}.values(), key=repr)))


class Intersection(_NAry):
    op = "Intersection"

    def contains(self, pts):
        out = np.ones(len(pts), bool)
        for r in self.regions:
            out &= r.contains(pts)
        return out

    def bounds(self):
        bs = [r.bounds() for r in self.regions]
        return (max(b[0] for b in bs), max(b[1] for b in bs), min(b[2] for b in bs), min(b[3] for b in bs))

    def canonical_key(self):
        return ("Intersection", tuple(sorted({repr(r.canonical_key()): r.canonical_key() for r in self.regions}.values(), key=repr)))


class Difference(Region):
    def __init__(self, a: Region, b: Region):
        self.a, self.b = a, b

    def contains(self, pts):
        return self.a.contains(pts) & ~self.b.contains(pts)

    def bounds(self):
        return self.a.bounds()

    def canonical_key(self):
        return ("Difference", self.a.canonical_key(), self.b.canonical_key())
