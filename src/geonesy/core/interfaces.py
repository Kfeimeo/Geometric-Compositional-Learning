"""Minimal structural protocols.  Operators depend on these and nothing else.

Coordinate system: right-handed 2-D Cartesian in arbitrary but consistent
length units ("ink units"; after `data.normalize` 1 unit = expression height).
InkML y grows downward; loaders keep the raw convention and document it.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Evaluable(Protocol):
    def evaluate(self, t: Any) -> Any:
        """t: scalar or array (...,) in [0,1] -> array (..., 3) = (x, y, r)."""


@runtime_checkable
class Connectable(Protocol):
    def start(self) -> Any: ...
    def end(self) -> Any: ...


@runtime_checkable
class MetricCurve(Protocol):
    def length(self) -> float: ...


@runtime_checkable
class DifferentiableCurve(Protocol):
    def derivative(self, t: Any, order: int = 1) -> Any: ...


@runtime_checkable
class Curve(Protocol):
    """The full mandatory curve interface f: [0,1] -> R^2 x R_{>=0}."""

    def evaluate(self, t: Any) -> Any: ...
    def start(self) -> Any: ...
    def end(self) -> Any: ...
    def length(self) -> float: ...
    def sample(self, n: int) -> Any: ...
    def bounds(self) -> tuple[float, float, float, float]: ...
    def canonical_key(self) -> tuple: ...
