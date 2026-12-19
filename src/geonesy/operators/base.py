"""Shared machinery for composition operators (generic over Curve protocol)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import generic


class DerivedCurve:
    """Mixin giving sample/start/end/bounds to operator results so they
    satisfy the Curve protocol again (closure under composition)."""

    def start(self):
        return self.evaluate(0.0)

    def end(self):
        return self.evaluate(1.0)

    def sample(self, n: int):
        return self.evaluate(np.linspace(0.0, 1.0, n))

    def bounds(self):
        return generic.bounds_by_sampling(self)

    def __repr__(self):
        return f"{type(self).__name__}<{self.canonical_key()[0]}>"


class JoinError(ValueError):
    """Raised when a partial operator (Join) is applied outside its domain."""
