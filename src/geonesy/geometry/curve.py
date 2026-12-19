"""Unified parametric primitive: f(t) = (x(t), y(t), r(t)), t in [0,1].

``CurveBase`` supplies every mandatory method from ``centerline`` + ``radius``.
Concrete primitives: Dot, Segment, Arc, Bezier (see sibling modules).

Contract (all primitives)
* evaluate(t): t scalar/array(...,) -> (...,3); numpy float64 or torch
  (differentiable w.r.t. t and w.r.t. tensor-valued parameters).
* start()/end(): evaluate(0)/evaluate(1), shape (3,).
* length(): python float, centerline arc length (detached from autograd).
* sample(n): evaluate(linspace(0,1,n)), shape (n,3).
* bounds(): (xmin,ymin,xmax,ymax) of the support region S(f).
* canonical_key(): nested tuple of exact float hex strings; run-stable.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..core.backend import backend_of, fkey, to_numpy
from . import generic
from .radius import ConstantRadius, RadiusFunction


class CurveBase:
    radius: RadiusFunction
    #: True when |gamma'(t)| is constant (already arc-length proportional).
    constant_speed: bool = False

    # ---- to be provided by subclasses -------------------------------------
    def centerline(self, t: Any) -> Any:
        raise NotImplementedError

    def _param_tensors(self) -> tuple:
        return ()

    # ---- mandatory interface ---------------------------------------------
    def evaluate(self, t: Any) -> Any:
        B = backend_of(t, *self._param_tensors())
        t = B.asarray(t)
        g = self.centerline(t)
        r = self.radius(t)
        return B.cat([g, B.asarray(r)[..., None]], axis=-1)

    def start(self):
        return self.evaluate(0.0)

    def end(self):
        return self.evaluate(1.0)

    def length(self) -> float:
        return generic.partial_length(self, 0.0, 1.0)

    def sample(self, n: int):
        return self.evaluate(np.linspace(0.0, 1.0, n))

    def bounds(self):
        return generic.bounds_by_sampling(self)

    def canonical_key(self) -> tuple:
        raise NotImplementedError

    # ---- optional capabilities (generic defaults) -------------------------
    def tangent(self, t):
        return generic.tangent(self, t)

    def arc_length(self, t: float) -> float:
        return generic.partial_length(self, 0.0, float(t))

    def n_params(self) -> int:
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}{self.canonical_key()[1:]}"


def _pt(p):
    """Keep torch tensors, convert everything else to float64 ndarray(2,)."""
    from ..core.backend import is_torch
    if is_torch(p):
        return p
    a = np.asarray(p, dtype=float)
    if a.shape != (2,):
        raise ValueError(f"expected a 2-D point, got shape {a.shape}")
    return a


def _pkey(p) -> tuple:
    a = to_numpy(p)
    return (fkey(a[0]), fkey(a[1]))


class Dot(CurveBase):
    """Degenerate zero-length curve gamma(t) = p, r(t) = radius(t).

    derivative == 0, tangent undefined (returned as 0), length == 0."""

    constant_speed = True

    def __init__(self, p, radius: RadiusFunction | None = None):
        self.p = _pt(p)
        self.radius = radius or ConstantRadius(0.0)

    def _param_tensors(self):
        return (self.p,)

    def centerline(self, t):
        B = backend_of(t, self.p)
        t = B.asarray(t)
        p = B.asarray(self.p)
        return B.stack([B.zeros_like(t) + p[0], B.zeros_like(t) + p[1]], axis=-1)

    def derivative(self, t, order: int = 1):
        B = backend_of(t, self.p)
        t = B.asarray(t)
        return B.stack([B.zeros_like(t), B.zeros_like(t)], axis=-1)

    def length(self):
        return 0.0

    def bounds(self):
        p = to_numpy(self.p)
        r = float(np.max(to_numpy(self.radius(np.linspace(0, 1, 17)))))
        return (p[0] - r, p[1] - r, p[0] + r, p[1] + r)

    def canonical_key(self):
        return ("Dot", _pkey(self.p), self.radius.key())

    def n_params(self):
        return 2 + self.radius.n_params()
