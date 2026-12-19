"""Radius (half stroke width) functions r: [0,1] -> R_{>=0}.

Centerline and width are fully decoupled: ``Curve = Centerline x RadiusFunction``.

Units: same length unit as the centerline coordinates.
Provenance of the width is explicit via ``status``:

* ``"measured"`` – real width information exists (e.g. offline image).
* ``"default"``  – a rendering parameter chosen by the user.
* ``"unknown"``  – the source (e.g. CROHME InkML) has no width; the numeric
  value is a nominal placeholder and MUST NOT be interpreted as data.

Non-negativity is guaranteed by construction (validated coefficients).
Every radius function has an exact tuple encoding (``key()``) and exact
``reverse`` / ``slice`` / ``scale`` so rewrite rules can push operators into
primitives without approximation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..core.backend import backend_of, fkey, is_torch, to_numpy

Status = str  # "measured" | "default" | "unknown"


def _check_nonneg(vals, what: str) -> None:
    v = to_numpy(vals)
    if np.any(v < 0) or not np.all(np.isfinite(v)):
        raise ValueError(f"{what} must be finite and >= 0, got {v}")


class RadiusFunction:
    status: Status = "default"

    def __call__(self, t: Any) -> Any:  # shape(t) -> shape(t)
        raise NotImplementedError

    def reverse(self) -> "RadiusFunction":
        raise NotImplementedError

    def slice(self, a: float, b: float) -> "RadiusFunction":
        raise NotImplementedError

    def scale(self, s: float) -> "RadiusFunction":
        raise NotImplementedError

    def key(self) -> tuple:
        raise NotImplementedError

    def n_params(self) -> int:
        raise NotImplementedError

    def is_continuous(self) -> bool:
        return True


@dataclass(frozen=True, eq=False)
class ConstantRadius(RadiusFunction):
    r0: Any = 0.0
    status: Status = "default"

    def __post_init__(self):
        _check_nonneg(self.r0, "r0")

    def __call__(self, t):
        B = backend_of(t, self.r0)
        t = B.asarray(t)
        return B.zeros_like(t) + self.r0

    def reverse(self):
        return self

    def slice(self, a, b):
        return self

    def scale(self, s):
        return ConstantRadius(abs(s) * self.r0, self.status)

    def key(self):
        return ("const", fkey(self.r0), self.status)

    def n_params(self):
        return 1


def UnknownRadius(nominal: float = 0.0) -> ConstantRadius:
    """Width placeholder for sources without width information (InkML)."""
    return ConstantRadius(nominal, "unknown")


@dataclass(frozen=True, eq=False)
class LinearRadius(RadiusFunction):
    r0: Any = 0.0
    r1: Any = 0.0
    status: Status = "default"

    def __post_init__(self):
        _check_nonneg(self.r0, "r0")
        _check_nonneg(self.r1, "r1")

    def __call__(self, t):
        B = backend_of(t, self.r0, self.r1)
        t = B.asarray(t)
        return (1 - t) * self.r0 + t * self.r1

    def reverse(self):
        return LinearRadius(self.r1, self.r0, self.status)

    def slice(self, a, b):
        return LinearRadius(self(a), self(b), self.status)

    def scale(self, s):
        return LinearRadius(abs(s) * self.r0, abs(s) * self.r1, self.status)

    def key(self):
        return ("linear", fkey(self.r0), fkey(self.r1), self.status)

    def n_params(self):
        return 2


def _de_casteljau_split(c, t):
    """Split Bernstein coefficients (n+1, ...) at t -> (left, right)."""
    pts = [c[i] for i in range(len(c))]
    left, right = [pts[0]], [pts[-1]]
    while len(pts) > 1:
        pts = [(1 - t) * pts[i] + t * pts[i + 1] for i in range(len(pts) - 1)]
        left.append(pts[0])
        right.append(pts[-1])
    return left, right[::-1]


def bernstein_slice(c, a, b):
    """Coefficients of the Bernstein polynomial restricted to [a,b] (exact)."""
    if b == 0.0:
        left, _ = _de_casteljau_split(c, 0.0)
        return left if a == 0.0 else left
    left, _ = _de_casteljau_split(c, b)  # [0,b]
    _, right = _de_casteljau_split(left, a / b)  # [a,b]
    return right


def bernstein_eval(c, t, B):
    """Evaluate sum_i B_i^n(t) c_i with de Casteljau (stable, differentiable).

    c: sequence of n+1 coefficients, each broadcastable against t[..., None]*0
    """
    pts = list(c)
    while len(pts) > 1:
        pts = [(1 - t) * pts[i] + t * pts[i + 1] for i in range(len(pts) - 1)]
    return pts[0]


@dataclass(frozen=True, eq=False)
class BernsteinRadius(RadiusFunction):
    """r(t) = sum_i B_i^n(t) c_i with all c_i >= 0 (sufficient for r >= 0)."""

    coeffs: tuple = (0.0,)
    status: Status = "default"

    def __post_init__(self):
        object.__setattr__(self, "coeffs", tuple(self.coeffs))
        for c in self.coeffs:
            _check_nonneg(c, "Bernstein coefficient")

    def __call__(self, t):
        B = backend_of(t, self.coeffs)
        t = B.asarray(t)
        return bernstein_eval([B.zeros_like(t) + c for c in self.coeffs], t, B)

    def reverse(self):
        return BernsteinRadius(self.coeffs[::-1], self.status)

    def slice(self, a, b):
        return BernsteinRadius(tuple(bernstein_slice(list(self.coeffs), a, b)), self.status)

    def scale(self, s):
        return BernsteinRadius(tuple(abs(s) * c for c in self.coeffs), self.status)

    def key(self):
        return ("bern", tuple(fkey(c) for c in self.coeffs), self.status)

    def n_params(self):
        return len(self.coeffs)


@dataclass(frozen=True, eq=False)
class PiecewiseRadius(RadiusFunction):
    """Piecewise radius; piece i lives on [breaks[i], breaks[i+1]) and is
    evaluated in its own local parameter.  Right-continuous at interior
    breaks; t = 1 belongs to the last piece.  May be discontinuous."""

    breaks: tuple = (0.0, 1.0)
    pieces: tuple = ()
    status: Status = "default"

    def __post_init__(self):
        br = tuple(float(b) for b in self.breaks)
        object.__setattr__(self, "breaks", br)
        object.__setattr__(self, "pieces", tuple(self.pieces))
        if len(br) != len(self.pieces) + 1 or br[0] != 0.0 or br[-1] != 1.0:
            raise ValueError("breaks must be 0=b0<...<bk=1 with k pieces")
        if any(br[i + 1] <= br[i] for i in range(len(br) - 1)):
            raise ValueError("breaks must be strictly increasing")

    def __call__(self, t):
        B = backend_of(t, *[getattr(p, "r0", 0.0) for p in self.pieces])
        t = B.asarray(t)
        out = B.zeros_like(t)
        k = len(self.pieces)
        for i, p in enumerate(self.pieces):
            lo, hi = self.breaks[i], self.breaks[i + 1]
            local = B.clip((t - lo) / (hi - lo), 0.0, 1.0)
            mask = (t >= lo) & ((t < hi) if i < k - 1 else (t <= hi + 1e-300))
            if i == 0:
                mask = mask | (t < lo)
            if i == k - 1:
                mask = mask | (t > hi)
            out = B.where(mask, p(local), out)
        return out

    def reverse(self):
        br = tuple(1.0 - b for b in self.breaks[::-1])
        return PiecewiseRadius(br, tuple(p.reverse() for p in self.pieces[::-1]), self.status)

    def slice(self, a, b):
        if not (0.0 <= a < b <= 1.0):
            if a == b:
                return ConstantRadius(float(to_numpy(self(a))), self.status)
            raise ValueError("slice needs 0<=a<=b<=1")
        brs, pcs = [0.0], []
        for i, p in enumerate(self.pieces):
            lo, hi = self.breaks[i], self.breaks[i + 1]
            l2, h2 = max(lo, a), min(hi, b)
            if h2 <= l2:
                continue
            pcs.append(p.slice((l2 - lo) / (hi - lo), (h2 - lo) / (hi - lo)))
            brs.append((h2 - a) / (b - a))
        brs[-1] = 1.0
        if len(pcs) == 1:
            return pcs[0]
        return PiecewiseRadius(tuple(brs), tuple(pcs), self.status)

    def scale(self, s):
        return PiecewiseRadius(self.breaks, tuple(p.scale(s) for p in self.pieces), self.status)

    def key(self):
        return ("piecewise", tuple(fkey(b) for b in self.breaks), tuple(p.key() for p in self.pieces), self.status)

    def n_params(self):
        return sum(p.n_params() for p in self.pieces) + len(self.pieces) - 1

    def is_continuous(self, tol: float = 0.0) -> bool:
        for i in range(len(self.pieces) - 1):
            a = float(to_numpy(self.pieces[i](1.0)))
            b = float(to_numpy(self.pieces[i + 1](0.0)))
            if abs(a - b) > tol:
                return False
        return True


def concat_radius(r1: RadiusFunction, r2: RadiusFunction, alpha: float) -> RadiusFunction:
    """Radius of a merged primitive: r1 on [0,alpha), r2 on [alpha,1] (exact)."""
    if r1.key() == r2.key() and isinstance(r1, ConstantRadius):
        return r1
    if alpha <= 0.0:
        return r2
    if alpha >= 1.0:
        return r1
    status = r1.status if r1.status == r2.status else "default"
    br, pcs = [0.0], []
    for r, lo, hi in ((r1, 0.0, alpha), (r2, alpha, 1.0)):
        if isinstance(r, PiecewiseRadius):
            for i, p in enumerate(r.pieces):
                pcs.append(p)
                br.append(lo + (hi - lo) * r.breaks[i + 1])
        else:
            pcs.append(r)
            br.append(hi)
    br[-1] = 1.0
    return PiecewiseRadius(tuple(br), tuple(pcs), status)


def radius_from_key(k: tuple) -> RadiusFunction:
    kind = k[0]
    f = float.fromhex
    if kind == "const":
        return ConstantRadius(f(k[1]), k[2])
    if kind == "linear":
        return LinearRadius(f(k[1]), f(k[2]), k[3])
    if kind == "bern":
        return BernsteinRadius(tuple(f(c) for c in k[1]), k[2])
    if kind == "piecewise":
        return PiecewiseRadius(tuple(f(b) for b in k[1]), tuple(radius_from_key(p) for p in k[2]), k[3])
    raise ValueError(k)
