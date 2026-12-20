"""Type B – exact set-valued inverses (preimages).

    B_f(T) = { x | f(x) in T }          B_{g o f}(T) = B_f(B_g(T))   (always)

Set representations (all exact, none sampled):
  FiniteSet, Interval (closed, 1-D), AffineSet {x | A x = b},
  ConstraintSet (implicit predicate; composition is function composition),
  UnionSet.
Maps with exact preimages: AffineMap, FiniteMap, Square (x -> x^2,
non-injective), generic Func (via ConstraintSet), Compose.
``ConstraintSystem`` solves shared-variable DAG targets *jointly*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np


class SetRep:
    def contains(self, x) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class FiniteSet(SetRep):
    items: frozenset

    def contains(self, x):
        return x in self.items


@dataclass(frozen=True)
class Interval(SetRep):
    lo: float
    hi: float

    def contains(self, x):
        return self.lo <= x <= self.hi

    @property
    def empty(self):
        return self.lo > self.hi


@dataclass(frozen=True)
class UnionSet(SetRep):
    parts: tuple

    def contains(self, x):
        return any(p.contains(x) for p in self.parts)


@dataclass
class ConstraintSet(SetRep):
    pred: Callable
    description: str = ""

    def contains(self, x):
        return bool(self.pred(x))


class AffineSet(SetRep):
    """{x in R^n | A x = b}.  Stored as (particular solution x0, orthonormal
    null-space basis Z); ``empty`` when the system is inconsistent."""

    def __init__(self, A, b, tol: float = 1e-9):
        A = np.atleast_2d(np.asarray(A, float))
        b = np.atleast_1d(np.asarray(b, float))
        self.A, self.b, self.tol = A, b, tol
        self.n = A.shape[1]
        x0, *_ = np.linalg.lstsq(A, b, rcond=None)
        self.empty = bool(np.linalg.norm(A @ x0 - b) > tol * max(1.0, np.linalg.norm(b)))
        self.x0 = x0
        _, s, vt = np.linalg.svd(A, full_matrices=True)
        rank = int((s > 1e-10 * max(s.max(), 1e-300)).sum()) if s.size else 0
        self.Z = vt[rank:].T                         # (n, n-rank)

    @property
    def dim(self) -> int:
        return -1 if self.empty else self.Z.shape[1]

    def contains(self, x):
        return (not self.empty) and bool(np.linalg.norm(self.A @ np.asarray(x, float) - self.b) <= 1e-7)

    def project(self, x):
        """Euclidean projection (min-change, Type C)."""
        x = np.asarray(x, float)
        return self.x0 + self.Z @ (self.Z.T @ (x - self.x0))

    def same_as(self, other: "AffineSet", tol=1e-7) -> bool:
        if self.empty or other.empty:
            return self.empty and other.empty
        if self.dim != other.dim:
            return False
        if not other.contains(self.x0) or not self.contains(other.x0):
            return False
        return bool(np.linalg.norm(other.A @ self.Z) <= tol and np.linalg.norm(self.A @ other.Z) <= tol)


# ---- maps -------------------------------------------------------------------
class SetMap:
    def __call__(self, x):
        raise NotImplementedError

    def preimage(self, T: SetRep) -> SetRep:
        # generic exact fallback: implicit constraint x |-> f(x) in T
        return ConstraintSet(lambda x, f=self, T=T: T.contains(f(x)), f"f^-1({T})")


@dataclass
class AffineMap(SetMap):
    M: np.ndarray
    c: np.ndarray

    def __post_init__(self):
        self.M = np.atleast_2d(np.asarray(self.M, float))
        self.c = np.atleast_1d(np.asarray(self.c, float))

    def __call__(self, x):
        return self.M @ np.asarray(x, float) + self.c

    def preimage(self, T):
        if isinstance(T, AffineSet):
            if T.empty:
                return AffineSet(np.zeros((1, self.M.shape[1])), [1.0])
            return AffineSet(T.A @ self.M, T.b - T.A @ self.c)
        if isinstance(T, UnionSet):
            return UnionSet(tuple(self.preimage(p) for p in T.parts))
        return super().preimage(T)


@dataclass
class FiniteMap(SetMap):
    table: dict

    def __call__(self, x):
        return self.table[x]

    def preimage(self, T):
        return FiniteSet(frozenset(x for x, y in self.table.items() if T.contains(y)))


class Square(SetMap):
    """x -> x^2 on R: non-injective, non-surjective, still exactly invertible as a set map."""

    def __call__(self, x):
        return x * x

    def preimage(self, T):
        if isinstance(T, Interval):
            lo, hi = max(T.lo, 0.0), T.hi
            if hi < 0 or lo > hi:
                return UnionSet(())
            a, b = np.sqrt(lo), np.sqrt(hi)
            return UnionSet((Interval(a, b), Interval(-b, -a)))
        if isinstance(T, UnionSet):
            return UnionSet(tuple(q for p in T.parts for q in self.preimage(p).parts))
        return super().preimage(T)


@dataclass
class ScalarAffine(SetMap):
    a: float
    c: float

    def __call__(self, x):
        return self.a * x + self.c

    def preimage(self, T):
        if isinstance(T, Interval):
            if self.a == 0:
                return Interval(-np.inf, np.inf) if T.contains(self.c) else UnionSet(())
            u, v = (T.lo - self.c) / self.a, (T.hi - self.c) / self.a
            return Interval(min(u, v), max(u, v))
        if isinstance(T, UnionSet):
            return UnionSet(tuple(self.preimage(p) for p in T.parts))
        return super().preimage(T)


@dataclass
class Compose(SetMap):
    """(g o f)(x) = g(f(x));  preimage uses the composition law."""
    g: SetMap
    f: SetMap

    def __call__(self, x):
        return self.g(self.f(x))

    def preimage(self, T):
        return self.f.preimage(self.g.preimage(T))


# ---- shared-variable DAGs ------------------------------------------------------
class ConstraintSystem:
    """Joint affine target constraints over named variables.

    Each node output y_k = sum_v M_kv x_v + c_k with a target y_k in {A y = b}
    contributes rows to ONE stacked system, so correlations between shared
    variables are kept (per-edge independent preimages would lose them)."""

    def __init__(self):
        self.vars: dict[str, slice] = {}
        self.n = 0
        self.rows, self.rhs = [], []

    def var(self, name: str, dim: int):
        self.vars[name] = slice(self.n, self.n + dim)
        self.n += dim
        return self

    def add(self, coeffs: dict, c, target_A=None, target_b=None):
        """Constraint target_A @ (sum_v coeffs[v] @ x_v + c) = target_b."""
        c = np.atleast_1d(np.asarray(c, float))
        m = len(c)
        M = np.zeros((m, self.n))
        for v, mat in coeffs.items():
            M[:, self.vars[v]] = np.atleast_2d(mat)
        A = np.eye(m) if target_A is None else np.atleast_2d(target_A)
        b = np.zeros(A.shape[0]) if target_b is None else np.atleast_1d(target_b)
        self.rows.append(A @ M)
        self.rhs.append(b - A @ c)
        return self

    def joint(self) -> AffineSet:
        A = np.zeros((len(self.rows), self.n)) if False else np.vstack([r if r.shape[1] == self.n else
                                                                         np.pad(r, ((0, 0), (0, self.n - r.shape[1])))
                                                                         for r in self.rows])
        return AffineSet(A, np.concatenate(self.rhs))

    def independent(self) -> list:
        """Per-constraint preimages (each ignores the others) – for comparison."""
        out = []
        for r, b in zip(self.rows, self.rhs):
            r = r if r.shape[1] == self.n else np.pad(r, ((0, 0), (0, self.n - r.shape[1])))
            out.append(AffineSet(r, b))
        return out

    def get(self, x, name):
        return np.asarray(x)[self.vars[name]]
