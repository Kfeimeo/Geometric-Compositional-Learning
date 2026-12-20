"""Explicit geometric predicates.

A predicate maps objects to a *signed, normalised residual* (scalar or small
vector; 0 = perfectly satisfied) and a soft score

    score = exp(-|residual|^2 / (2 sigma^2)).

``sigma`` (tolerance) is the learnable parameter; ``fit_sigma`` is its
closed-form ML estimate from positive examples.  ``project`` returns the
minimum-change modification of the *latent* second argument that makes the
residual zero (Type-C inverse); ``preimage`` returns a description of the
full solution set (Type-B) when available.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.backend import to_numpy
from ..geometry import generic


class Predicate:
    name = "Predicate"
    sigma: float = 0.1
    arity = 2

    def __init__(self, sigma: float | None = None):
        if sigma is not None:
            self.sigma = float(sigma)

    def residual(self, *objs):
        raise NotImplementedError

    def score(self, *objs) -> float:
        r = np.atleast_1d(np.asarray(self.residual(*objs), float))
        return float(math.exp(-float(r @ r) / (2 * self.sigma ** 2)))

    def holds(self, *objs, k: float = 2.0) -> bool:
        r = np.atleast_1d(np.asarray(self.residual(*objs), float))
        return bool(np.linalg.norm(r) <= k * self.sigma)

    def fit_sigma(self, examples) -> float:
        """ML estimate of sigma from positive example tuples."""
        r = np.array([np.sum(np.square(self.residual(*e))) for e in examples])
        d = np.atleast_1d(np.asarray(self.residual(*examples[0]))).size
        self.sigma = float(math.sqrt(max(r.mean() / d, 1e-12)))
        return self.sigma

    def preimage(self, target, context):
        raise NotImplementedError(f"{self.name}: no closed-form preimage")

    def project(self, target, context):
        raise NotImplementedError(f"{self.name}: no closed-form projection")

    def explain(self, *objs) -> dict:
        r = self.residual(*objs)
        return {"predicate": self.name, "residual": np.asarray(r).tolist(), "sigma": self.sigma,
                "score": self.score(*objs), "formula": (self.__doc__ or "").strip().split("\n")[0]}


def unit_dir(c) -> np.ndarray:
    """Unit chord direction end-start (zero vector for closed/degenerate)."""
    a, b = to_numpy(c.start())[:2], to_numpy(c.end())[:2]
    d = b - a
    n = np.linalg.norm(d)
    return d / n if n > 1e-12 else np.zeros(2)


def bbox_of(o) -> np.ndarray:
    return np.asarray(o.bounds() if hasattr(o, "bounds") else o, float)


def size_of(o) -> float:
    b = bbox_of(o)
    return float(max(b[2] - b[0], b[3] - b[1], 1e-9))
