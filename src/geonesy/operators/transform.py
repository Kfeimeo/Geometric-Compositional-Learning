"""Similarity transforms: gamma' = s Q gamma + b, r' = |s| r.

Q is a rotation by ``theta`` optionally composed with the reflection
diag(1,-1) (applied first).  General affine maps are deliberately excluded:
a disk cross-section would become an ellipse, which (x,y,r) cannot represent.
s == 0 is rejected (not invertible).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.backend import backend_of, fkey, to_numpy
from ..geometry import generic
from .base import DerivedCurve


@dataclass(frozen=True)
class Similarity:
    s: float = 1.0          # scale, s > 0 (reflection has its own flag)
    theta: float = 0.0      # rotation angle [rad]
    reflect: bool = False   # apply y -> -y before rotating
    bx: float = 0.0
    by: float = 0.0

    def __post_init__(self):
        if not self.s > 0:
            raise ValueError("Similarity needs s > 0 (use reflect for mirror images)")

    def matrix(self) -> np.ndarray:
        c, s_ = math.cos(self.theta), math.sin(self.theta)
        Q = np.array([[c, -s_], [s_, c]])
        if self.reflect:
            Q = Q @ np.diag([1.0, -1.0])
        return self.s * Q

    def apply_points(self, P):
        B = backend_of(P)
        P = B.asarray(P)
        M = self.matrix()
        x = M[0, 0] * P[..., 0] + M[0, 1] * P[..., 1] + self.bx
        y = M[1, 0] * P[..., 0] + M[1, 1] * P[..., 1] + self.by
        return B.stack([x, y], axis=-1)

    def compose(self, other: "Similarity") -> "Similarity":
        """(self o other)(x) = self(other(x))."""
        refl = self.reflect ^ other.reflect
        theta = self.theta + (-other.theta if self.reflect else other.theta)
        b = self.matrix() @ np.array([other.bx, other.by]) + np.array([self.bx, self.by])
        return Similarity(self.s * other.s, _wrap(theta), refl, float(b[0]), float(b[1]))

    def inverse(self) -> "Similarity":
        Minv = np.linalg.inv(self.matrix())
        b = -Minv @ np.array([self.bx, self.by])
        theta = self.theta if self.reflect else -self.theta
        return Similarity(1.0 / self.s, _wrap(theta), self.reflect, float(b[0]), float(b[1]))

    def is_identity(self, tol: float = 0.0) -> bool:
        return (abs(self.s - 1) <= tol and abs(_wrap(self.theta)) <= tol and not self.reflect
                and abs(self.bx) <= tol and abs(self.by) <= tol)

    def key(self) -> tuple:
        return (fkey(self.s), fkey(_wrap(self.theta)), bool(self.reflect), fkey(self.bx), fkey(self.by))

    @staticmethod
    def from_key(k) -> "Similarity":
        f = float.fromhex
        return Similarity(f(k[0]), f(k[1]), bool(k[2]), f(k[3]), f(k[4]))

    @staticmethod
    def from_two_points(p0, p1, q0, q1) -> "Similarity":
        """The unique orientation-preserving similarity with p0->q0, p1->q1
        (requires p0 != p1 and q0 != q1)."""
        p0, p1, q0, q1 = (np.asarray(v, float)[:2] for v in (p0, p1, q0, q1))
        dp, dq = p1 - p0, q1 - q0
        lp, lq = np.linalg.norm(dp), np.linalg.norm(dq)
        if lp == 0 or lq == 0:
            raise ValueError("degenerate two-point correspondence")
        s = lq / lp
        theta = math.atan2(dq[1], dq[0]) - math.atan2(dp[1], dp[0])
        T = Similarity(s, _wrap(theta))
        b = q0 - T.matrix() @ p0
        return Similarity(s, _wrap(theta), False, float(b[0]), float(b[1]))


def _wrap(a: float) -> float:
    a = math.fmod(a, 2 * math.pi)
    if a > math.pi:
        a -= 2 * math.pi
    elif a <= -math.pi:
        a += 2 * math.pi
    return a


def Translate(bx, by):
    return Similarity(1.0, 0.0, False, float(bx), float(by))


def Rotate(theta, about=(0.0, 0.0)):
    c = np.asarray(about, float)
    R = Similarity(1.0, _wrap(theta))
    b = c - R.matrix() @ c
    return Similarity(1.0, _wrap(theta), False, float(b[0]), float(b[1]))


def UniformScale(s, about=(0.0, 0.0)):
    c = np.asarray(about, float)
    return Similarity(float(s), 0.0, False, float(c[0] * (1 - s)), float(c[1] * (1 - s)))


def Reflection(axis_angle=0.0):
    """Mirror about the line through the origin with direction ``axis_angle``."""
    return Similarity(1.0, _wrap(2 * axis_angle), True, 0.0, 0.0)


class Transformed(DerivedCurve):
    def __init__(self, T: Similarity, f):
        self.T, self.f = T, f

    def evaluate(self, t):
        v = self.f.evaluate(t)
        B = backend_of(v)
        xy = self.T.apply_points(v[..., :2])
        return B.cat([xy, (self.T.s * v[..., 2])[..., None]], axis=-1)

    def length(self):
        return self.T.s * generic.length(self.f)

    def derivative(self, t, order: int = 1):
        d = generic.derivative(self.f, t, order)
        B = backend_of(d)
        M = self.T.matrix()
        return B.stack([M[0, 0] * d[..., 0] + M[0, 1] * d[..., 1],
                        M[1, 0] * d[..., 0] + M[1, 1] * d[..., 1]], axis=-1)

    def canonical_key(self):
        return ("Xform", self.T.key(), self.f.canonical_key())


def transform(T: Similarity, f):
    return Transformed(T, f)
