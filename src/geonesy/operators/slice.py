"""Slice(f,a,b)(t) = f(a + (b-a) t), 0 <= a <= b <= 1.  a == b is a
zero-length curve located at f(a)."""
from __future__ import annotations

from ..core.backend import backend_of, fkey
from ..geometry import generic
from .base import DerivedCurve


class Sliced(DerivedCurve):
    def __init__(self, f, a: float, b: float):
        a, b = float(a), float(b)
        if not (0.0 <= a <= b <= 1.0):
            raise ValueError(f"Slice needs 0 <= a <= b <= 1, got ({a}, {b})")
        self.f, self.a, self.b = f, a, b

    def evaluate(self, t):
        B = backend_of(t)
        return self.f.evaluate(self.a + (self.b - self.a) * B.asarray(t))

    def length(self):
        if self.a == 0.0 and self.b == 1.0:
            return generic.length(self.f)
        if hasattr(self.f, "arc_length") and getattr(self.f, "constant_speed", False):
            return self.f.arc_length(self.b) - self.f.arc_length(self.a)
        return generic.partial_length(self.f, self.a, self.b)

    def derivative(self, t, order: int = 1):
        B = backend_of(t)
        k = (self.b - self.a) ** order
        return k * generic.derivative(self.f, self.a + (self.b - self.a) * B.asarray(t), order)

    def canonical_key(self):
        return ("Slice", fkey(self.a), fkey(self.b), self.f.canonical_key())


def slice_curve(f, a: float, b: float):
    return Sliced(f, a, b)
