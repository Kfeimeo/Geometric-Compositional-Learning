"""Type E – norm-constrained steepest descent (local learning only).

    d* = argmin_d  g^T d   s.t.  ||d|| = 1,        theta <- theta + eta d*

  L2          d = -g / ||g||_2
  L1          d = -sign(g_i) e_i,  i = argmax |g_i|   (ties: lowest index)
  Linf        d = -sign(g)
  weighted L2 d = -M^{-1} g / sqrt(g^T M^{-1} g)      (d^T M d = 1, M SPD)

What is normalised is the UPDATE DIRECTION – not the parameters, not the
gradient signal inside the autograd graph, not a Jacobian.  With
M = J^T J + lambda I the weighted direction is the *normalised damped
Gauss-Newton* direction (see docs/mathematics.md §8).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

EPS = 1e-300


def steepest_direction(g, norm: str = "l2", M=None, tol: float = 1e-14):
    """Unit-norm minimiser of g.d; returns the zero vector if |g| <= tol."""
    g = np.asarray(g, float)
    if not np.all(np.isfinite(g)):
        raise FloatingPointError("non-finite gradient")
    if np.max(np.abs(g)) <= tol:
        return np.zeros_like(g)
    if norm == "l2":
        return -g / np.linalg.norm(g)
    if norm == "l1":
        d = np.zeros_like(g)
        i = int(np.argmax(np.abs(g)))          # first maximal index on ties
        d.flat[i] = -np.sign(g.flat[i])
        return d
    if norm == "linf":
        return -np.sign(g)
    if norm == "weighted":
        if M is None:
            raise ValueError("weighted norm needs M")
        v = np.linalg.solve(M, g)              # stable solve, no explicit inverse
        q = float(g @ v)
        if q <= 0:
            raise np.linalg.LinAlgError("M is not positive definite")
        return -v / np.sqrt(q)
    raise ValueError(norm)


def norm_value(d, norm: str, M=None) -> float:
    d = np.asarray(d, float)
    if norm == "l2":
        return float(np.linalg.norm(d))
    if norm == "l1":
        return float(np.abs(d).sum())
    if norm == "linf":
        return float(np.abs(d).max())
    if norm == "weighted":
        return float(np.sqrt(d @ M @ d))
    raise ValueError(norm)


def tangent_project(u, g):
    """Riemannian gradient on the unit sphere: (I - u u^T) g."""
    u = np.asarray(u, float)
    return g - u * float(u @ g)


def retract(u):
    return u / max(np.linalg.norm(u), EPS)


def finite_difference_grad(f: Callable, x, h: float = 1e-6):
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


@dataclass
class Result:
    x: np.ndarray
    f: float
    iterations: int
    converged: bool
    history: list = field(default_factory=list)
    reason: str = ""


def minimize(f: Callable, grad: Callable, x0, norm: str = "l2", metric: Optional[Callable] = None,
             eta0: float = 1.0, shrink: float = 0.5, grow: float = 1.5, c1: float = 1e-4,
             max_iter: int = 500, gtol: float = 1e-8, ftol: float = 1e-14, scales=None,
             sphere: bool = False, trust_region: Optional[float] = None) -> Result:
    """Norm-constrained steepest descent with adaptive step, Armijo
    backtracking, optional trust region (eta <= trust_region), optional unit
    sphere constraint (tangent projection + retraction) and per-parameter
    ``scales`` (dimension normalisation: optimisation runs in x / scales).

    metric(x) -> SPD matrix M for norm="weighted"."""
    x = np.asarray(x0, float).copy()
    s = np.ones_like(x) if scales is None else np.asarray(scales, float)
    fx = f(x)
    eta = eta0
    hist = [fx]
    for it in range(1, max_iter + 1):
        g = np.asarray(grad(x), float) * s                 # gradient w.r.t. scaled variables
        if sphere:
            g = tangent_project(x, g)
        if not np.all(np.isfinite(g)):
            return Result(x, fx, it, False, hist, "non-finite gradient")
        if np.linalg.norm(g) <= gtol:
            return Result(x, fx, it - 1, True, hist, "gradient tolerance")
        M = metric(x) if (norm == "weighted" and metric is not None) else None
        d = steepest_direction(g, norm, M)
        slope = float(g @ d)
        if trust_region is not None:
            eta = min(eta, trust_region)
        ok = False
        for _ in range(60):
            xn = x + eta * d * s
            if sphere:
                xn = retract(xn)
            fn = f(xn)
            if np.isfinite(fn) and fn <= fx + c1 * eta * slope:
                ok = True
                break
            eta *= shrink
        if not ok:
            return Result(x, fx, it, False, hist, "line search failed")
        done = abs(fx - fn) <= ftol * max(1.0, abs(fx))
        x, fx = xn, fn
        hist.append(fx)
        eta *= grow
        if done:
            return Result(x, fx, it, True, hist, "function tolerance")
    return Result(x, fx, max_iter, False, hist, "max iterations")
