"""Curve-level predicates.  Distinct notions are kept distinct:

Intersect      – centerlines cross (transversal intersection anywhere)
EndpointTouch  – an endpoint of one centerline coincides with an endpoint of the other
Tangent        – centerlines touch with parallel tangents at the contact
SmoothJoin     – f(1)=g(0) AND tangent continuity (oriented)
Closed         – topological closure of ONE curve: f(0)=f(1)
(stroke-region contact is `predicates.layout.Overlap` on regions/boxes)
"""
from __future__ import annotations

import numpy as np

from ..core.backend import to_numpy
from ..geometry import generic
from .base import Predicate, size_of, unit_dir


def _xy(c, n=65):
    return to_numpy(c.sample(n))[:, :2]


class Parallel(Predicate):
    """residual = det(u, v)  (u, v unit chord directions; signed sine of the angle)."""
    name = "Parallel"
    sigma = 0.15

    def residual(self, f, g):
        u, v = unit_dir(f), unit_dir(g)
        return float(u[0] * v[1] - u[1] * v[0])

    def preimage(self, target, context):
        """All directions v with det(u,v)=0: the two rays {+u, -u}."""
        u = unit_dir(context)
        return [u, -u]

    def project(self, target, context):
        """Rotate the latent curve ``target`` about its midpoint by the smallest
        angle making it parallel to ``context`` (min-change, Type C)."""
        from ..operators.transform import Rotate, Transformed
        u, v = unit_dir(context), unit_dir(target)
        ang = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)       # angle from u to v
        if abs(ang) > np.pi / 2:
            ang -= np.sign(ang) * np.pi
        mid = to_numpy(target.evaluate(0.5))[:2]
        return Transformed(Rotate(-ang, mid), target)


class Perpendicular(Predicate):
    """residual = dot(u, v)  (u, v unit chord directions)."""
    name = "Perpendicular"
    sigma = 0.15

    def residual(self, f, g):
        return float(unit_dir(f) @ unit_dir(g))


class Collinear(Predicate):
    """residual = (det(u,v), dist(mid(g), line(f)) / size)."""
    name = "Collinear"
    sigma = 0.1

    def residual(self, f, g):
        u, v = unit_dir(f), unit_dir(g)
        a = to_numpy(f.start())[:2]
        m = to_numpy(g.evaluate(0.5))[:2] - a
        return np.array([u[0] * v[1] - u[1] * v[0], (u[0] * m[1] - u[1] * m[0]) / max(size_of(f), size_of(g))])


def _polyline_intersections(P, Q):
    """Proper intersection points of two polylines (vectorised segment test)."""
    p, r = P[:-1][:, None], (P[1:] - P[:-1])[:, None]
    q, s = Q[:-1][None], (Q[1:] - Q[:-1])[None]
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / den
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
    ok = (np.abs(den) > 1e-14) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    ii, jj = np.nonzero(ok)
    return [(float((i + t[i, j]) / (len(P) - 1)), float((j + u[i, j]) / (len(Q) - 1))) for i, j in zip(ii, jj)]


class Intersect(Predicate):
    """residual = min centerline distance / size (0 iff the centerlines meet)."""
    name = "Intersect"
    sigma = 0.05

    def crossings(self, f, g, n=65):
        return _polyline_intersections(_xy(f, n), _xy(g, n))

    def residual(self, f, g):
        if self.crossings(f, g):
            return 0.0
        P, Q = _xy(f, 33), _xy(g, 33)
        d = np.linalg.norm(P[:, None] - Q[None], axis=-1).min()
        return float(d / max(size_of(f), size_of(g)))


class EndpointTouch(Predicate):
    """residual = min_{a in ends(f), b in ends(g)} |a-b| / size."""
    name = "EndpointTouch"
    sigma = 0.08

    def _ends(self, f, g):
        E = [to_numpy(f.start())[:2], to_numpy(f.end())[:2]]
        G = [to_numpy(g.start())[:2], to_numpy(g.end())[:2]]
        return min(((np.linalg.norm(a - b), i, j) for i, a in enumerate(E) for j, b in enumerate(G)))

    def residual(self, f, g):
        return float(self._ends(f, g)[0] / max(size_of(f), size_of(g)))

    def project(self, target, context):
        """Type C: both latent endpoints move to their midpoint (see
        operators.join.endpoint_projection for the oriented f(1)=g(0) case)."""
        from ..operators.join import endpoint_projection
        return endpoint_projection(context, target)


class Tangent(Predicate):
    """residual = (min distance / size, |det(t_f, t_g)| at the closest pair)."""
    name = "Tangent"
    sigma = 0.1

    def residual(self, f, g):
        ts = np.linspace(0, 1, 65)
        P, Q = _xy(f), _xy(g)
        D = np.linalg.norm(P[:, None] - Q[None], axis=-1)
        i, j = np.unravel_index(np.argmin(D), D.shape)
        a, b = generic.tangent(f, ts[i]), generic.tangent(g, ts[j])
        return np.array([D[i, j] / max(size_of(f), size_of(g)), abs(a[0] * b[1] - a[1] * b[0])])


class SmoothJoin(Predicate):
    """residual = (|f(1)-g(0)| / size, det(t_f(1), t_g(0)));  requires t_f.t_g > 0."""
    name = "SmoothJoin"
    sigma = 0.1

    def residual(self, f, g):
        a, b = to_numpy(f.end())[:2], to_numpy(g.start())[:2]
        tf, tg = generic.tangent(f, 1.0), generic.tangent(g, 0.0)
        cross = tf[0] * tg[1] - tf[1] * tg[0]
        if tf @ tg <= 0:
            cross = np.sign(cross) if cross != 0 else 1.0   # reversal: maximal violation
        return np.array([np.linalg.norm(a - b) / max(size_of(f), size_of(g)), cross])


class Closed(Predicate):
    """residual = |f(0) - f(1)| / length(f)."""
    name = "Closed"
    sigma = 0.08
    arity = 1

    def residual(self, f):
        L = generic.length(f)
        if L <= 0:
            return 1.0
        return float(np.linalg.norm(to_numpy(f.start())[:2] - to_numpy(f.end())[:2]) / L)


class SameLength(Predicate):
    """residual = log(L_f / L_g)."""
    name = "SameLength"
    sigma = 0.2

    def residual(self, f, g):
        return float(np.log(max(generic.length(f), 1e-12) / max(generic.length(g), 1e-12)))

    def preimage(self, target, context):
        """Lengths L with residual in the interval target=(lo,hi): [L_c e^lo, L_c e^hi]."""
        L = generic.length(context)
        return (L * np.exp(target[0]), L * np.exp(target[1]))


class Symmetric(Predicate):
    """residual = symmetric Chamfer distance between g and the mirror image of f
    about the given axis (point, angle), divided by size."""
    name = "Symmetric"
    sigma = 0.08

    def __init__(self, axis_point=(0.0, 0.0), axis_angle=np.pi / 2, sigma=None):
        super().__init__(sigma)
        self.p, self.ang = np.asarray(axis_point, float), float(axis_angle)

    def residual(self, f, g):
        from ..geometry.similarity import chamfer
        from ..operators.transform import Reflection, Translate
        T = Translate(*self.p).compose(Reflection(self.ang)).compose(Translate(*(-self.p)))
        return float(chamfer(T.apply_points(_xy(f)), _xy(g)) / max(size_of(f), size_of(g)))
