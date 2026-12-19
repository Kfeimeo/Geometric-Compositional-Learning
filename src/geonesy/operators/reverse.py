"""Rev(f)(t) = f(1 - t).  Exact involution: reverse(reverse(f)) is f."""
from __future__ import annotations

from ..core.backend import backend_of
from ..geometry import generic
from .base import DerivedCurve


class Reversed(DerivedCurve):
    def __init__(self, f):
        self.f = f

    def evaluate(self, t):
        B = backend_of(t)
        return self.f.evaluate(1.0 - B.asarray(t))

    def length(self):
        return generic.length(self.f)

    def derivative(self, t, order: int = 1):
        B = backend_of(t)
        return ((-1.0) ** order) * generic.derivative(self.f, 1.0 - B.asarray(t), order)

    def canonical_key(self):
        return ("Rev", self.f.canonical_key())


def reverse(f):
    """Structural involution: Rev(Rev(f)) returns the *same object* f."""
    if isinstance(f, Reversed):
        return f.f
    return Reversed(f)
