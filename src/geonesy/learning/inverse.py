"""Operator interface for inverse learning and the five inverse types.

  A  exact inverse            (bijective operators; analytic)
  B  exact set-valued inverse (preimage.py)
  C  geometric projection     (projection.py; min-change onto the solution set)
  D  approximate inverse      (target_propagation.py; damped Gauss-Newton, pinv)
  E  local automatic differentiation (normalized_gradient.py)

Every operator states its own type; ``UsageLog`` counts which types a
training run actually used.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.backend import to_numpy
from ..operators.group import OrderedGroup
from ..operators.join import Joined, join
from ..operators.reverse import reverse
from ..operators.transform import Similarity, Transformed

TYPES = {"A": "exact inverse", "B": "set-valued preimage", "C": "geometric projection",
         "D": "approximate inverse", "E": "local autodiff"}


@dataclass
class UsageLog:
    counts: Counter = field(default_factory=Counter)

    def use(self, kind: str, n: int = 1):
        assert kind in TYPES
        self.counts[kind] += n

    def fractions(self) -> dict:
        tot = sum(self.counts.values()) or 1
        return {TYPES[k]: self.counts.get(k, 0) / tot for k in TYPES}


class Operator:
    """y = F(x; theta)."""
    inverse_type = "E"

    def forward(self, x):
        raise NotImplementedError

    def inverse(self, target, context=None):
        raise NotImplementedError(f"{type(self).__name__} has no single-valued inverse")

    def preimage(self, target, context=None):
        raise NotImplementedError

    def project(self, target, current_state):
        raise NotImplementedError

    def local_loss(self, target, current_state) -> float:
        d = to_numpy(self.forward(current_state)) - to_numpy(target)
        return float(0.5 * np.sum(d * d))


class SimilarityOp(Operator):
    """Points (n,2) or curves under a similarity; exact inverse T^{-1}."""
    inverse_type = "A"

    def __init__(self, T: Similarity):
        self.T = T

    def forward(self, x):
        return self.T.apply_points(x) if not hasattr(x, "evaluate") else Transformed(self.T, x)

    def inverse(self, target, context=None):
        Ti = self.T.inverse()
        return Ti.apply_points(target) if not hasattr(target, "evaluate") else Transformed(Ti, target)


class ReverseOp(Operator):
    inverse_type = "A"

    def forward(self, x):
        return reverse(x)

    def inverse(self, target, context=None):
        return reverse(target)


class JoinOp(Operator):
    """Join with its split record: forward returns the Joined curve (which
    stores ``parts``); the inverse reads them back (exact, Type A)."""
    inverse_type = "A"

    def forward(self, parts):
        return join(*parts)

    def inverse(self, target: Joined, context=None):
        return target.parts

    def target_split(self, target_points: np.ndarray, joined: Joined) -> list:
        """Decompose a target sampled at uniform t (n,2) into per-part targets
        using the breakpoints (exact index bookkeeping, no fitting)."""
        n = len(target_points)
        t = np.linspace(0, 1, n)
        b = joined.breakpoints()
        return [target_points[(t >= b[i]) & (t <= b[i + 1])] for i in range(len(b) - 1)]


class GroupOp(Operator):
    inverse_type = "A"

    def forward(self, members):
        return OrderedGroup(members)

    def inverse(self, target, context=None):
        return target.members


def exact_inverse_chain(ops: list, y):
    """(f_k o ... o f_1)^{-1} = f_1^{-1} o ... o f_k^{-1} (all Type A)."""
    for op in reversed(ops):
        y = op.inverse(y)
    return y
