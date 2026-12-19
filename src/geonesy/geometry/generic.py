"""Capability-based generic curve functions.

Each function uses the object's own method when it exists and otherwise a
numerical fallback that only needs ``evaluate``.  This is what keeps the
composition operators independent of concrete primitive types.

Numerical precision of fallbacks (float64):
* derivative: central differences, h=1e-5  -> abs err ~1e-9 * |f'''|.
* length: composite 8-point Gauss-Legendre on 32 panels -> rel err < 1e-9
  for smooth curves, ~1e-4 for curves with interior kinks.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..core.backend import backend_of, to_numpy

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def xy(curve, t):
    return curve.evaluate(t)[..., :2]


def derivative(curve, t: Any, order: int = 1):
    """d^k gamma / dt^k, shape (..., 2).  Differentiable iff the curve's own
    ``derivative`` is (the finite-difference fallback is numpy-only)."""
    if hasattr(curve, "derivative"):
        return curve.derivative(t, order)
    t = np.asarray(to_numpy(t), dtype=float)
    h = 1e-5 if order == 1 else 1e-3
    tc = np.clip(t, h, 1 - h)  # shift stencil inside [0,1]
    if order == 1:
        return (to_numpy(xy(curve, tc + h)) - to_numpy(xy(curve, tc - h))) / (2 * h)
    if order == 2:
        return (to_numpy(xy(curve, tc + h)) - 2 * to_numpy(xy(curve, tc)) + to_numpy(xy(curve, tc - h))) / h**2
    raise NotImplementedError("generic derivative supports order 1, 2")


def speed(curve, t):
    d = to_numpy(derivative(curve, t, 1))
    return np.hypot(d[..., 0], d[..., 1])


def partial_length(curve, a: float, b: float, panels: int = 32) -> float:
    """Arc length of the centerline between parameters a <= b."""
    if b <= a:
        return 0.0
    if hasattr(curve, "breakpoints"):          # piecewise curve: integrate smooth pieces separately
        cuts = [float(c) for c in np.asarray(curve.breakpoints()) if a < c < b]
        if cuts:
            knots = [a, *cuts, b]
            return float(sum(_smooth_length(curve, knots[i], knots[i + 1], panels) for i in range(len(knots) - 1)))
    return _smooth_length(curve, a, b, panels)


def _smooth_length(curve, a: float, b: float, panels: int) -> float:
    edges = np.linspace(a, b, panels + 1)
    mid, half = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
    ts = mid[:, None] + half[:, None] * _GL_X[None, :]
    return float(np.sum(speed(curve, ts) * _GL_W[None, :] * half[:, None]))


def length(curve) -> float:
    if hasattr(curve, "length"):
        return float(curve.length())
    return partial_length(curve, 0.0, 1.0)


def tangent(curve, t):
    """Unit tangent (..., 2); zero vector where speed vanishes (degenerate)."""
    d = to_numpy(derivative(curve, t, 1))
    n = np.hypot(d[..., 0], d[..., 1])[..., None]
    return np.where(n > 1e-14, d / np.maximum(n, 1e-300), 0.0)


def curvature(curve, t):
    """Signed curvature kappa = det(g', g'') / |g'|^3 ; 0 where degenerate."""
    if hasattr(curve, "curvature"):
        return curve.curvature(t)
    d1 = to_numpy(derivative(curve, t, 1))
    d2 = to_numpy(derivative(curve, t, 2))
    num = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    den = np.hypot(d1[..., 0], d1[..., 1]) ** 3
    return np.where(den > 1e-14, num / np.maximum(den, 1e-300), 0.0)


def project(curve, point, n: int = 129, iters: int = 30):
    """Closest centerline parameter to ``point`` -> (t*, distance).

    Dense sampling + golden-section refinement in the best bracket.  Global
    optimum is guaranteed only up to the sampling resolution 1/(n-1)."""
    if hasattr(curve, "project"):
        return curve.project(point)
    p = np.asarray(point, dtype=float)
    ts = np.linspace(0, 1, n)
    d = np.linalg.norm(to_numpy(xy(curve, ts)) - p, axis=-1)
    i = int(np.argmin(d))
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, n - 1)]
    g = (np.sqrt(5) - 1) / 2
    f = lambda u: float(np.linalg.norm(to_numpy(xy(curve, u)) - p))
    c, dd = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(dd)
    for _ in range(iters):
        if fc < fd:
            hi, dd, fd = dd, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, dd, fd
            dd = lo + g * (hi - lo)
            fd = f(dd)
    tb = (lo + hi) / 2
    fb = f(tb)
    if d[i] < fb:
        return float(ts[i]), float(d[i])
    return float(tb), fb


def sample(curve, n: int):
    if hasattr(curve, "sample"):
        return curve.sample(n)
    return curve.evaluate(np.linspace(0.0, 1.0, n))


def bounds_by_sampling(curve, n: int = 129):
    """Approximate bounds of the support region S(f) (centerline +- r)."""
    s = to_numpy(curve.evaluate(np.linspace(0.0, 1.0, n)))
    r = s[:, 2]
    return (float(np.min(s[:, 0] - r)), float(np.min(s[:, 1] - r)),
            float(np.max(s[:, 0] + r)), float(np.max(s[:, 1] + r)))


def split(curve, t: float):
    """Generic split -> (Slice(f,0,t), Slice(f,t,1)); type-specific exact
    subdivision is reached through canonicalisation of the Slice."""
    from ..operators.slice import Sliced
    return Sliced(curve, 0.0, t), Sliced(curve, t, 1.0)
