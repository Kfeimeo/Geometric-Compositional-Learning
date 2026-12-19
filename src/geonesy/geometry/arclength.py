"""Normalised arc-length canonical parameterisation.

    s(t) = (1/L) * int_0^t |gamma'(u)| du,      canonical_f(t) = f(s^{-1}(t))

The radius is reparameterised together with the centerline (we compose the
whole map f, not only gamma).  Analytic for constant-speed curves (Segment,
Arc, Dot: s(t) = t).  Otherwise a monotone table (Gauss-Legendre cumulative
lengths on ``n`` panels) + linear inversion + 2 Newton steps.

Degenerate cases
* L == 0: canonical_f = f (identity map); documented convention.
* local zero speed (cusps, repeated samples): s is non-decreasing; the
  generalised inverse s^{-1}(v) = inf{t : s(t) >= v} is used, so the flat
  parameter interval collapses to a single point (as desired).
* self-intersections / closed curves: no special treatment needed (arc
  length is intrinsic); start point of closed curves is handled by
  ``canonical.normalizer`` not here.
* discontinuous radius: preserved; breakpoints move to their arc-length
  positions.
``t_of_s`` / ``s_of_t`` expose the mapping so provenance (original InkML
time order / parameter) is never lost.
"""
from __future__ import annotations

import numpy as np

from ..core.backend import backend_of, is_torch, to_numpy
from ..operators.base import DerivedCurve
from . import generic


class ArcLengthParam(DerivedCurve):
    def __init__(self, f, n: int = 256):
        self.f = f
        self.L = generic.length(f)
        self.identity = bool(getattr(f, "constant_speed", False)) or self.L == 0.0
        if not self.identity:
            brk = getattr(f, "breakpoints", None)
            edges = np.linspace(0.0, 1.0, n + 1)
            if brk is not None:  # put panel edges on kinks for accuracy
                edges = np.unique(np.concatenate([edges, np.asarray(brk())]))
            seg = np.array([generic.partial_length(f, a, b, panels=1) for a, b in zip(edges[:-1], edges[1:])])
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            self.L = float(cum[-1]) if cum[-1] > 0 else self.L
            self._t = edges
            self._s = cum / cum[-1]

    # mapping (numpy) --------------------------------------------------------
    def s_of_t(self, t):
        t = np.asarray(to_numpy(t), float)
        return t if self.identity else np.interp(t, self._t, self._s)

    def t_of_s(self, s):
        s = np.asarray(to_numpy(s), float)
        if self.identity:
            return s
        # generalised inverse on the monotone table (left-most preimage)
        idx = np.clip(np.searchsorted(self._s, s, side="left"), 1, len(self._s) - 1)
        s0, s1 = self._s[idx - 1], self._s[idx]
        t0, t1 = self._t[idx - 1], self._t[idx]
        w = np.where(s1 > s0, (s - s0) / np.maximum(s1 - s0, 1e-300), 0.0)
        t = t0 + w * (t1 - t0)
        for _ in range(2):  # Newton polish inside the bracket
            f_val = np.vectorize(lambda a, b: generic.partial_length(self.f, a, b, panels=1))(t0, t) / self.L + s0 - s
            sp = generic.speed(self.f, t) / self.L
            step = np.where(sp > 1e-12, f_val / np.maximum(sp, 1e-300), 0.0)
            t = np.clip(t - step, t0, t1)
        return np.where(s <= 0, 0.0, np.where(s >= 1, 1.0, t))

    # Curve interface -------------------------------------------------------
    def evaluate(self, t):
        if self.identity:
            return self.f.evaluate(t)
        if is_torch(t):  # mapping is detached; gradient flows through f only
            import torch
            u = torch.as_tensor(self.t_of_s(t), dtype=torch.float64)
            return self.f.evaluate(u)
        return self.f.evaluate(self.t_of_s(t))

    def length(self):
        return self.L

    constant_speed = True

    def arc_length(self, t):
        return float(t) * self.L

    def canonical_key(self):
        return ("ArcLen", self.f.canonical_key())


def arc_length_param(f, n: int = 256):
    if isinstance(f, ArcLengthParam):
        return f
    return ArcLengthParam(f, n)


def resample_polyline(P: np.ndarray, n: int):
    """Arc-length resampling of an observed polyline (m,2) -> (n,2).

    Returns (Q, u) where u[k] in [0, m-1] is the fractional source index of
    Q[k] (the reparameterisation map kept for provenance).  Repeated points
    (zero-length steps) are handled by the generalised inverse."""
    P = np.asarray(P, float)
    if len(P) == 1:
        return np.repeat(P, n, 0), np.zeros(n)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(d)])
    if cum[-1] == 0:
        return np.repeat(P[:1], n, 0), np.zeros(n)
    s = np.linspace(0, cum[-1], n)
    idx = np.clip(np.searchsorted(cum, s, side="left"), 1, len(cum) - 1)
    w = np.where(d[idx - 1] > 0, (s - cum[idx - 1]) / np.maximum(d[idx - 1], 1e-300), 0.0)
    Q = P[idx - 1] + w[:, None] * (P[idx] - P[idx - 1])
    return Q, (idx - 1) + w
